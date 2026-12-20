# SPDX-License-Identifier: MIT
"""Records of the 3D TDSE's kernels and fields, the trajectory-level estimators, vector TDCIS, the Maxwell-Bloch
cascades, the ionic coherence of Kr+, the many-mode QED chain and the vibronic model of silane.

* ``tdse3d_kernels_and_fields`` -- the compiled velocity-gauge step (bit for bit the reference kernel), the
  array-namespace batch with parallel cyclic reduction (``tdse3d.run_batch_xp``: numpy here, cupy on a GPU), two-colour
  fields of any relative polarization (``tdse3d.polarized.TwoColourVectorPulse``: the parallel field against the
  linear solver, the selection rules of orthogonal omega - 2 omega, the quadratic growth of the even harmonics in a
  weak second colour) and photoelectrons under BSV from the 3D TDSE (``strong_field.photoelectron_quadrature``: the
  enhancement of the two-photon peak and the bunching of the electron number against their perturbative closed forms)
  (docs/tdse3d_kernels_and_fields.py).
* ``trajectory_estimators`` -- the trajectory-level estimators for one arm of a twin beam and for unequal Schmidt
  weights, and the stratified and quasi-Monte-Carlo importance samplers, against exact moments.
* ``vector_tdcis`` -- TDCIS in a field of any polarization (``manybody.VectorTDCIS``) against the m-conserving TDCIS,
  its rotations and helicities, and the 3D TDSE in a circular field; argon in Ruberti et al.'s circularly polarized
  pulse (docs/vector_tdcis.py).
* ``maxwell_bloch_cascade_domain`` -- the stochastic Maxwell-Bloch noise models against the exact cascaded master
  equation (the Hermitian variant is exact for one emitter, and its excess for cascades grows with the number of
  emitters and does not change with the step).
* ``ionic_coherence_ata`` -- the Kr+ fine-structure coherence probed by the 3d -> 4p^-1 lines of attosecond transient
  absorption (``atto_interferometry.ionic_coherence``; the ion from TDCIS with spin-orbital holes).
* ``qed_mode_chain`` -- many quantized harmonic modes as a matrix product state (``qedhhg.MultimodeQEDChain``) against
  the dense chain, the dense star, the two-mode grid propagator of ``qedhhg.harmonic_modes`` and the classical current
  (docs/qed_mode_chain.py).
* ``vibronic_sih4`` -- the electronic coherence of neutral silane's excited states B and C and its vibronic decoherence.

Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).
"""
from __future__ import annotations

import json
import math
import os
from math import factorial

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "KERNELS_CASCADES_META"]


def _data(name: str) -> dict:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _missing(key: str, part: str, script: str) -> ValidationResult:
    return ValidationResult(key, f"{part}_part_computed", False, 0.0, "computed", f"{script} {part} has not been run")


# ------------------------------------------------------------------------------------------- 3D TDSE kernels and fields
_register(BenchmarkDataset(
    key="tdse3d_kernels_and_fields", library_record=True,
    paper="The native 3D TDSE: a compiled velocity-gauge kernel, an array-namespace "
          "(numpy / cupy) batch, two-colour fields of any polarization, photoelectrons under bright squeezed vacuum",
    year=2026, reference="tdse3d.propagate, tdse3d.xp_batch, tdse3d.polarized, strong_field.photoelectron_spectra "
                         "; docs/tdse3d_kernels_and_fields.py (docs/data/tdse3d_kernels_and_fields.json)",
    doi="", platform="the library's 3D TDSE of hydrogen (Numerov and FE-DVR grids), tSURFF",
    quantities={}, qualitative=["the n-photon peak under single-mode BSV is enhanced by <I^n>/<I>^n = (2n-1)!! and the "
                                "electrons of a K-photon process are bunched with g2 = (4K-1)!!/((2K-1)!!)^2 in the "
                                "perturbative limit"],
    missing_for_quantitative=[]))


def _kernels_and_fields_validator() -> list:
    key = "tdse3d_kernels_and_fields"
    out = []
    # ---- live: the fast velocity kernel against the reference compiled kernel (bit for bit), on a small grid
    from ..tdse3d.grid import RadialGrid
    from ..tdse3d.propagate import HAVE_NUMBA_VELOCITY, VelocityPairs, coupling_coefficients
    if HAVE_NUMBA_VELOCITY:
        g = RadialGrid(0.1, 60.0)
        lv = np.arange(0, 21)
        c = coupling_coefficients(21, 0)[:20]
        rng = np.random.default_rng(0)
        phi0 = (rng.normal(size=(lv.size, g.n)) + 1j * rng.normal(size=(lv.size, g.n))) * np.exp(-g.r / 10)[None, :]
        vp = VelocityPairs(g, lv, c)
        a, b, ref = phi0.copy(), phi0.copy(), phi0.copy()
        for k in range(20):
            A = 0.3 * math.sin(0.1 * k)
            vp.step(a, A, 0.05, backend="numba")
            vp.step(b, A, 0.05, backend="numba-reference")
            vp.step(ref, A, 0.05, backend="numpy")
        same = bool(np.array_equal(a, b))
        dev = float(np.abs(a - ref).max() / np.abs(ref).max())
        out.append(ValidationResult(key, "fast_velocity_kernel_is_bit_identical", same and dev < 1e-13, dev,
                                    "bit for bit the reference compiled kernel; numpy reference within 1e-13",
                                    f"20 steps of the velocity-gauge pair step at l_max 20 on 600 radial points: identical arrays "
                                    f"({same}); against the numpy reference {dev:.1e}"))
    d = _data("tdse3d_kernels_and_fields.json")
    v = d.get("velocity")
    if v:
        t1 = v["threads_1"]
        tn = v[max((k for k in v if k.startswith("threads_")), key=lambda s: int(s.split("_")[1]))]
        ok = bool(v["bit_identical"]) and t1["speedup"] > 1.0
        out.append(ValidationResult(key, "velocity_kernel_timing_documented", ok, float(t1["speedup"]),
                                    "documented: the shared-work kernel faster than the reference compiled kernel, bit for bit, single-threaded "
                                    "at l_max 60 (the fastest of alternating blocks of ten steps)",
                                    f"l_max {v['l_max']}, {v['n_radial']} radial points: {t1['fast_ms']:.1f} ms per step against "
                                    f"{t1['reference_ms']:.1f} (x {t1['speedup']:.2f}, one thread), the length-gauge interaction "
                                    f"{t1['length_ms']:.1f} ms; {tn['fast_ms']:.1f} against {tn['reference_ms']:.1f} ms on all "
                                    f"{v['cores']} cores of the machine that measured it (loaded); identical states after {v['steps']} "
                                    "steps: " + str(v["bit_identical"]) + ".  The velocity gauge stays more expensive than the "
                                    "length gauge: every step needs the cosines and sines of the rotations and a "
                                    "banded Cholesky factor for each pair, both set by A(t)"))
    else:
        out.append(_missing(key, "velocity", "docs/tdse3d_kernels_and_fields.py"))
    # ---- live: the array-namespace batch with numpy against the numba batch
    from ..tdse3d.batch import run_batch
    from ..tdse3d.pulses import LibraryPulse
    from ..tdse3d.solver import TDSE3D
    from ..tdse3d.xp_batch import run_batch_xp
    sb = TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2)
    pulses = [LibraryPulse(E0, 0.114, 1) for E0 in (0.03, 0.06, 0.09)]
    ra = run_batch(sb, pulses, dt=0.05, pts_per_cycle=40)
    rb = run_batch_xp(sb, pulses, dt=0.05, pts_per_cycle=40)
    dev = max(float(np.abs(x["acceleration"] - y["acceleration"]).max() / np.abs(x["acceleration"]).max()) for x, y in zip(ra, rb))
    xp = d.get("xp", {})
    extra = (f"; at l_max 20 on a 60-bohr grid (dr 0.1, two 800-nm cycles) the dipole within {max(xp['dipole_dev']):.1e} and the "
             f"acceleration (the Coulomb force, singular at the origin) within {max(xp['acceleration_dev']):.1e} (docs/tdse3d_kernels_and_fields.py xp)"
             if xp else "")
    ok_xp = not xp or (max(xp["dipole_dev"]) < 1e-12 and max(xp["acceleration_dev"]) < 1e-11)
    out.append(ValidationResult(key, "xp_batch_matches_the_numba_batch", bool(dev < 1e-12) and ok_xp, dev,
                                "< 1e-12 of the largest acceleration (l_max 8); 1e-12 dipole and 1e-11 acceleration at l_max 20",
                                f"three shots on the same grid, array operations and cyclic reduction (numpy) against the numba "
                                f"Thomas sweeps: {dev:.1e}{extra}; the cupy run is a cluster job"))
    out.append(ValidationResult(key, "cyclic_reduction_solves_the_crank_nicolson_systems", bool(rb[0]["pcr_residual"] < 1e-13),
                                float(rb[0]["pcr_residual"]), "< 1e-13",
                                "the residual of the precomputed cyclic reduction on a random right-hand side (relative)"))
    tc = d.get("two_colour")
    if tc:
        par = tc["parallel"]
        out.append(ValidationResult(key, "parallel_two_colour_matches_the_linear_solver", bool(par["dev"] < 1e-12 and par["transverse"] < 1e-12),
                                    float(par["dev"]), "< 1e-12 of the largest dipole",
                                    f"omega + 2 omega (ratio {par['ratio']}, phase {par['phase']}) along x in the polarized solver "
                                    f"against the linear FE-DVR solver along z: {par['dev']:.1e}, transverse {par['transverse']:.1e}"))
        o6, o10 = tc["orthogonal"]["6"], tc["orthogonal"]["10"]
        ok = (o10["odd_leak"] < 5e-3 and o10["even_leak"] < 5e-2 and o10["odd_leak"] < o6["odd_leak"] / 2
              and o10["even_leak"] < o6["even_leak"] / 2)
        out.append(ValidationResult(key, "orthogonal_two_colour_selection_rules", bool(ok), float(o10["even_leak"]),
                                    "odd harmonics along omega's axis, even along 2 omega's; the leakage falls with the flat top",
                                    f"hydrogen, 400 nm, ratio 0.5: the power of the wrong polarization relative to the right one "
                                    f"is at most {o6['odd_leak']:.1e} (odd) and {o6['even_leak']:.1e} (even) with a 6-cycle pulse, "
                                    f"{o10['odd_leak']:.1e} and {o10['even_leak']:.1e} with 10 cycles (one-cycle ramps): the "
                                    f"dynamical symmetry t -> t + T/2, x -> -x of the carrier, broken only by the envelope"))
    else:
        out.append(_missing(key, "two_colour", "docs/tdse3d_kernels_and_fields.py"))
    wc = d.get("weak_colour")
    if wc:
        er = wc["even_power_ratio"]
        dev = max(abs(float(wc["norm_ratio"]) / 2.0 - 1.0), max(abs(float(x) / 4.0 - 1.0) for x in er.values()))
        out.append(ValidationResult(key, "weak_second_colour_gives_first_order_even_harmonics", bool(dev < 0.02), dev,
                                    "the response odd in the second colour doubles (norm) and quadruples (even-harmonic power) "
                                    "when it doubles, within 2 %",
                                    f"parallel omega + 2 omega on the Numerov solver (hydrogen, 400 nm, 0.05 a.u., six cycles), "
                                    f"eps = +-0.01 and +-0.02: [a(eps) - a(-eps)]/2 grows by {float(wc['norm_ratio']):.4f} in norm and by "
                                    + ", ".join(f"{float(x):.3f} (H{n})" for n, x in er.items()) + " in power: the even harmonics are "
                                    "first order in the second colour (the full spectrum's even windows also hold the wings of the "
                                    "odd harmonics, which interfere)"))
    else:
        out.append(_missing(key, "weak_colour", "docs/tdse3d_kernels_and_fields.py"))
    bs = d.get("bsv")
    if bs:
        n4, n8 = bs["nodes_4"], bs["nodes_8"]
        cf = bs["closed_forms"]
        e2 = float(n8["enhancement"][0])
        dev2 = abs(e2 / cf["peak_enhancement"][0] - 1)
        out.append(ValidationResult(key, "bsv_two_photon_peak_enhancement", bool(dev2 < 0.02), e2, "3 = <I^2>/<I>^2 within 2 %",
                                    f"hydrogen at omega = 0.3 a.u. (two-photon ionization), single-mode BSV of mean peak field "
                                    f"{bs['E0_mean']} a.u., 10-cycle shots, the 3D TDSE with tSURFF on Gauss-gamma nodes: the "
                                    f"two-photon peak is {e2:.4f} times its coherent value at the mean intensity "
                                    f"({100 * (e2 / 3 - 1):+.2f} %, the shots' saturation); the three- and four-photon windows "
                                    f"({float(n8['enhancement'][1]):.2f} and {float(n8['enhancement'][2]):.2f}, not 15 and 105) hold "
                                    f"mostly the spectral wings of the two-photon peak at this intensity"))
        g2 = float(n8["electron_g2_1e6_atoms"])
        devg = abs(g2 / cf["electron_g2_K2"] - 1)
        out.append(ValidationResult(key, "bsv_electron_number_bunching", bool(devg < 0.02), g2, "(4K-1)!!/((2K-1)!!)^2 = 35/3 within 2 %",
                                    f"the electron count of 1e6 atoms per shot (binomial within a shot, mixed over the shots): "
                                    f"g2 = {g2:.4f} against {cf['electron_g2_K2']:.4f} for a two-photon process "
                                    f"({100 * (g2 / cf['electron_g2_K2'] - 1):+.2f} %), Fano factor {float(n8['electron_fano_1e6_atoms']):.1f}: "
                                    f"the photon statistics imprinted on the electrons (Heimerl et al. 2024) from first principles"))
        conv = max(abs(float(a) / float(b) - 1) for a, b in zip(n4["ensemble_peaks"][:1] + [n4["electron_g2_1e6_atoms"]],
                                                              n8["ensemble_peaks"][:1] + [n8["electron_g2_1e6_atoms"]]))
        out.append(ValidationResult(key, "bsv_quadrature_converged_in_the_nodes", bool(conv < 1e-3), conv, "< 1e-3 between 4 and 8 nodes",
                                    f"the two-photon peak and the electron g2 on 4 and 8 Gauss-gamma nodes differ by {conv:.1e} (the "
                                    f"rule is exact for a yield polynomial in the intensity up to degree 7 with 4 nodes)"))
    else:
        out.append(_missing(key, "bsv", "docs/tdse3d_kernels_and_fields.py"))
    return out


# ------------------------------------------------------------------------------------------------ trajectory estimators
_register(BenchmarkDataset(
    key="trajectory_estimators", library_record=True,
    paper="Trajectory-level estimators for twin-beam and unequal-weight BSV waveforms, and the stratified and "
          "quasi-Monte-Carlo importance samplers",
    year=2026, reference="ensembles.estimators.sample_waveform_coefficients; the cumulants of weighted "
                         "chi-square sums", doi="", platform="moments of the relative pulse energy with exact references",
    quantities={}, qualitative=["the whitened energy of any Schmidt weights is chi-square, so energy stratification and "
                                "the exponential tilt carry over with exact weights"],
    missing_for_quantitative=[]))


def _energy_moment(w: np.ndarray, twin: bool, p: int = 4) -> float:
    """E[X^4] of X = sum_k |c_k|^2 from the cumulants of the weighted chi-square (degenerate) or exponential (twin) sum."""
    k = [(factorial(n - 1) * float(np.sum(w ** n))) * (1.0 if twin else 2.0 ** (n - 1)) for n in (1, 2, 3, 4)]
    k1, k2, k3, k4 = k
    return k4 + 4 * k3 * k1 + 3 * k2 ** 2 + 6 * k2 * k1 ** 2 + k1 ** 4


def _trajectory_estimators_validator() -> list:
    from ..ensembles.estimators import sample_waveform_coefficients
    key = "trajectory_estimators"
    out = []
    rng = np.random.default_rng(2028)
    methods = ("plain", "energy-stratified", "importance", "stratified-importance", "qmc", "qmc-importance")
    zmax, rows, sd = 0.0, [], {}
    for stat in ("degenerate", "twin_beam"):
        for wts in (None, (0.6, 0.3, 0.1)):
            w = np.full(3, 1 / 3) if wts is None else np.asarray(wts) / np.sum(wts)
            ref = _energy_moment(w, stat == "twin_beam")
            for m in methods:
                vals = np.array([float(np.sum(wt * np.sum(np.abs(c) ** 2, axis=1) ** 4))
                                 for c, wt in (sample_waveform_coefficients(256, 3, m, rng=rng, kappa=2.0, mode_weights=w, statistics=stat)
                                               for _ in range(40))])
                z = abs(vals.mean() - ref) / (vals.std(ddof=1) / math.sqrt(len(vals)) + 1e-300)
                zmax = max(zmax, z)
                sd[(stat, wts, m)] = float(vals.std(ddof=1) / ref)
            rows.append(f"{stat} {'equal' if wts is None else 'unequal'}")
    out.append(ValidationResult(key, "twin_beam_and_unequal_weight_estimators_are_unbiased", bool(zmax < 4.0), zmax,
                                "|z| < 4 for all 24 estimates (40 replicas of 256 draws each)",
                                "E[X^4] of the relative pulse energy for three modes, degenerate and twin-beam, equal and unequal "
                                "(0.6, 0.3, 0.1) Schmidt weights, six methods, against the exact moment of the weighted sum: the "
                                f"largest |mean - exact| / standard error is {zmax:.2f}"))
    r1 = sd[("degenerate", None, "stratified-importance")] / sd[("degenerate", None, "importance")]
    r2 = sd[("degenerate", (0.6, 0.3, 0.1), "qmc-importance")] / sd[("degenerate", (0.6, 0.3, 0.1), "plain")]
    r3 = sd[("twin_beam", (0.6, 0.3, 0.1), "qmc-importance")] / sd[("twin_beam", (0.6, 0.3, 0.1), "plain")]
    out.append(ValidationResult(key, "stratified_and_qmc_importance_reduce_the_spread", bool(r1 < 0.1 and r2 < 0.2 and r3 < 0.2),
                                max(r1, r2, r3), "the replica spread of E[X^4] below 0.1 (equal) and 0.2 (unequal) of the reference method",
                                f"stratified importance against importance (equal degenerate weights): {r1:.3f}; quasi-Monte-Carlo "
                                f"importance against plain (unequal weights): {r2:.3f} degenerate, {r3:.3f} twin beam.  On the SFA's "
                                f"end of the mean spectrum the target of the native 3D TDSE runs (half an order at 128 waveforms) is the "
                                f"comparison clamp_factor_estimators/stratified_and_qmc_importance_reach_half_an_order_at_128"))
    # the equal-weight degenerate draws against their direct construction
    from scipy import stats
    same = True
    for m in ("energy-stratified", "importance"):
        c1, w1 = sample_waveform_coefficients(64, 4, m, rng=np.random.default_rng(11), kappa=2.5)
        g = np.random.default_rng(11)
        gg = g.normal(size=(64, 4))
        direction = gg / np.linalg.norm(gg, axis=1, keepdims=True)
        if m == "energy-stratified":
            X = stats.gamma.ppf((np.arange(64) + g.uniform(size=64)) / 64, 2.0, scale=0.5)
            c2, w2 = np.sqrt(X)[:, None] * direction, np.full(64, 1 / 64)
        else:
            X = g.gamma(2.0, 2.5 * 0.5, size=64)
            c2, w2 = np.sqrt(X)[:, None] * direction, 2.5 ** 2 * np.exp(-X * 2.0 * (1 - 1 / 2.5)) / 64
        same = same and bool(np.array_equal(c1, c2) and np.allclose(w1, w2, rtol=0, atol=0))
    out.append(ValidationResult(key, "equal_weight_draws_unchanged", same, float(same), "identical draws and weights",
                                "energy-stratified and importance draws of four equal degenerate modes equal their direct "
                                "construction (Gamma(2) energies on random directions) for the same random numbers"))
    return out


# --------------------------------------------------------------------------------------------------------- vector TDCIS
_register(BenchmarkDataset(
    key="vector_tdcis", library_record=True,
    paper="TDCIS in a field of any polarization: the circularly polarized pulse of "
          "Ruberti, Averbukh and Mintert, Phys. Rev. X 14, 041042 (2024)",
    year=2026, reference="manybody.tdcis_vector; docs/vector_tdcis.py (docs/data/vector_tdcis.json)",
    doi="", platform="hydrogen (one spin-orbital hole) against the m-conserving TDCIS and the 3D TDSE in all (l, m); argon's "
                     "3p spin-orbital holes in the paper's pulse",
    quantities={}, qualitative=["without particle-hole Coulomb coupling beyond the hole's monopole"],
    missing_for_quantitative=[]))


def _tdcis_vector_validator() -> list:
    from ..manybody.hartree_fock import CentralPotentialReference
    from ..manybody.tdcis import TDCIS
    from ..manybody.tdcis_vector import VectorTDCIS
    from ..tdse3d.fedvr import FEDVRGrid
    from ..tdse3d.polarized import PolarizedAtom, PolarizedPulse
    from ..tdse3d.potentials import Coulomb
    from ..tdse3d.pulses import LibraryPulse
    key = "vector_tdcis"
    out = []
    bounds = np.arange(0, 30.0 + 1e-9, 2.0)
    ref = CentralPotentialReference(Coulomb(1.0), FEDVRGrid(bounds, 10))
    L, w, E0 = 3, 0.5, 0.05
    p = LibraryPulse(E0, w, 2.0)
    n_t = 40
    n_sub = int(np.ceil(p.tau / n_t / 0.32 - 1e-9))
    ts = np.arange(n_t * n_sub + 1) * (p.tau / n_t / n_sub)
    lin = TDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", coupling="none", l_max=L, e_cut=30.0)
    dl = lin.run(p, ts, observe_every=n_sub)["dipole"][:n_t]
    vt = VectorTDCIS(ref, hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", l_max=L, e_cut=30.0)
    dz = vt.run(None, ts, observe_every=n_sub, field=lambda x: (0.0, 0.0, float(p.field(np.array([x]))[0])))["dipole"][:n_t]
    dx = vt.run(None, ts, observe_every=n_sub, field=lambda x: (float(p.field(np.array([x]))[0]), 0.0, 0.0))["dipole"][:n_t]
    sc = float(np.abs(dl).max())
    e1 = float(max(np.abs(dz[:, 2] - dl).max(), np.abs(dz[:, :2]).max())) / sc
    e2 = float(max(np.abs(dx[:, 0] - dz[:, 2]).max(), np.abs(dx[:, 1:]).max())) / sc
    out.append(ValidationResult(key, "z_field_is_the_m_conserving_tdcis", bool(e1 < 1e-12 and e2 < 1e-12), max(e1, e2), "< 1e-12 of the largest dipole",
                                f"hydrogen (one spin-orbital hole), l_max {L}, two cycles at 0.5 a.u.: a field along z gives the linearly "
                                f"polarized TDCIS (the same eigenbasis and propagator) within {e1:.1e}; along x the z run rotated within {e2:.1e}"))
    cp, cm = PolarizedPulse(E0, w, 2.0, eps=1.0, helicity=1), PolarizedPulse(E0, w, 2.0, eps=1.0, helicity=-1)
    rp = vt.run(cp, ts, observe_every=n_sub)["dipole"][:n_t]
    rm = vt.run(cm, ts, observe_every=n_sub)["dipole"][:n_t]
    mir = float(max(np.abs(rp[:, 0] - rm[:, 0]).max(), np.abs(rp[:, 1] + rm[:, 1]).max())) / float(np.abs(rp).max())
    out.append(ValidationResult(key, "helicities_are_mirror_images", bool(mir < 1e-12), mir, "< 1e-12",
                                "the two helicities of a circular field: d_x equal, d_y opposite"))
    errs, hs = [], []
    for dt in (0.1, 0.05):
        r = PolarizedAtom(Coulomb(1.0), l_max=L, bounds=bounds, order=10, r_abs=30.0, width=1.0).run(cp, dt=dt, pts_per_cycle=n_t // 2)
        errs.append(float(np.max(np.abs(r["dipole"] - rp))))
        hs.append(float(r["dt"]))
    order = math.log(errs[0] / errs[1]) / math.log(hs[0] / hs[1])
    out.append(ValidationResult(key, "circular_field_is_the_3d_tdse", bool(abs(order - 2) < 0.05 and errs[1] < 1e-4 * float(np.abs(rp).max())),
                                order, "the deviation from the 3D TDSE falls as dt^2 (its split step), within 1e-4 at the finer step",
                                f"a circular field: TDCIS against PolarizedAtom (the 3D TDSE in all (l, m) on the same FE-DVR grid) at "
                                f"dt = {hs[0]:.3f} and {hs[1]:.3f}: {errs[0]:.2e} and {errs[1]:.2e} (order {order:.3f})"))
    d = _data("vector_tdcis.json")
    runs = sorted((v for k, v in d.items() if k.startswith("argon_l")), key=lambda v: v["l_max"])
    if len(runs) >= 2:
        a, b = runs[-2], runs[-1]
        dS = abs(b["chsh_max"] - a["chsh_max"])
        conv = dS < 0.05 and abs(b["ionized"] / a["ionized"] - 1) < 0.1
        out.append(ValidationResult(key, "argon_bell_value_reduced_documented", bool(conv), dS,
                                    "the reduced computation of Ruberti et al.'s Bell test is converged in l_max: the largest CHSH "
                                    "value and the ionization at the two largest l_max computed here within 0.05 and 10 %",
                                    f"argon in Ruberti et al.'s pulse (2 eV, 5e13 W/cm^2, three cycles, circular), TDCIS without "
                                    f"particle-hole coupling but with the hole's monopole, angle- and energy-integrated: l_max {a['l_max']} "
                                    f"and {b['l_max']}: ionized {a['ionized']:.3e} and {b['ionized']:.3e}; S_max {a['chsh_max']:.3f} and "
                                    f"{b['chsh_max']:.3f}; negativity {a['negativity']:.3f} and {b['negativity']:.3f}; photoelectron spin "
                                    f"polarization {a['spin_polarization']:+.3f} and {b['spin_polarization']:+.3f} -- "
                                    + ("converged by that criterion" if conv else "not converged in l_max: the runs at l_max 10-14 are "
                                       "the comparison records_at_scale/argon_bell_value_converged_in_l_max")
                                    + "; the paper's 2.17-2.45 are for photoelectrons resolved in energy (and angle) with the full "
                                      "coupling (RMT)"))
    elif runs:
        a = runs[0]
        out.append(ValidationResult(key, "argon_bell_value_reduced_documented", False, float(a["chsh_max"]),
                                    "the reduced computation of Ruberti et al.'s Bell test is converged in l_max (one l_max computed: "
                                    "its convergence is the comparison records_at_scale/argon_bell_value_converged_in_l_max, l_max 10-14)",
                                    f"argon in Ruberti et al.'s pulse (2 eV, 5e13 W/cm^2, three cycles, circular), TDCIS without "
                                    f"particle-hole coupling but with the hole's monopole, angle- and energy-integrated, l_max {a['l_max']}: "
                                    f"ionized {a['ionized']:.3e}, S_max {a['chsh_max']:.3f}, negativity {a['negativity']:.3f}, "
                                    f"photoelectron spin polarization {a['spin_polarization']:+.3f}; the paper's 2.17-2.45 are for "
                                    "photoelectrons resolved in energy (and angle) with the full coupling (RMT)"))
    else:
        out.append(_missing(key, "argon", "docs/vector_tdcis.py"))
    return out


# ----------------------------------------------------------------------------------------------- Maxwell-Bloch cascades
_register(BenchmarkDataset(
    key="maxwell_bloch_cascade_domain", library_record=True,
    paper="The domain of the stochastic Maxwell-Bloch noise models: cascades of single emitters against the exact "
          "cascaded master equation (the diagnosis of the independent-code runs' cascades of 4-7 emitters)",
    year=2026, reference="propagation.maxwell_bloch; cascaded_exact",
    doi="", platform="one emitter per slice, gamma 0.6, Gamma_u 1, all excited, tau 0-4",
    quantities={}, qualitative=["the Hermitian variant's excess for cascades is a property of the equations, not of the step"],
    missing_for_quantitative=[]))


def _mb_domain_validator() -> list:
    from ..propagation import maxwell_bloch as MB
    key = "maxwell_bloch_cascade_domain"
    tau = np.linspace(0.0, 4.0, 41)
    rows = {}
    for n, subs in ((1, (4,)), (2, (4,)), (4, (4, 16))):
        ex = MB.cascaded_exact(n, 0.6, 1.0, tau)
        med = MB.MaxwellBlochMedium(atoms=1.0, gamma=0.6, gamma_u=1.0, n_slices=n)
        for sub in subs:
            r = MB.simulate(med, tau, 20000, variant="hermitian", seed=7, substeps=sub)
            ph = float(np.trapezoid(r["flux"], tau) / np.trapezoid(ex["flux"], tau))
            se = float(np.sqrt(np.trapezoid(np.asarray(r["flux_err"]) ** 2, tau)) / np.trapezoid(ex["flux"], tau))
            rows[(n, sub)] = (ph, se)
    (p1, s1), (p2, s2), (p4, s4), (p4f, s4f) = rows[(1, 4)], rows[(2, 4)], rows[(4, 4)], rows[(4, 16)]
    out = [ValidationResult(key, "hermitian_noise_is_exact_for_one_emitter", bool(abs(p1 - 1) < 3 * s1 + 2e-3), p1 - 1,
                            "the photons of one emitter within three standard errors",
                            f"20,000 trajectories: {p1:.4f} +- {s1:.4f} of the exact output")]
    step_dev = abs(p4 - p4f) / math.hypot(s4, s4f)
    ok = step_dev < 3.0 and (p4 - 1) > 3 * s4 and (p2 - 1) > 3 * s2 and p4 > p2
    out.append(ValidationResult(key, "hermitian_cascade_excess_is_not_the_step", bool(ok), p4 - 1,
                                "the excess grows with the cascade and does not change with the step (documented domain)",
                                f"photons over the exact cascade: two emitters {p2:.4f} +- {s2:.4f}, four {p4:.4f} +- {s4:.4f} at 4 steps "
                                f"per interval and {p4f:.4f} +- {s4f:.4f} at 16 ({step_dev:.1f} combined standard errors apart): "
                                "the Hermitian equations' closure of the emitters' correlations, the cause of the independent-code runs' "
                                "5.2-7.5 % for 4-7 emitters (hermitian_within_4sigma, a documented failure)"))
    g = _data("maxwell_bloch_gain.json")
    if g:
        parts, ok = [], True
        for v in ("hermitian", "phenomenological"):
            st = g[v]["steps"]
            ks = sorted(st, key=int)
            fin = all(st[k]["finite"] and st[k]["populations_in_range"] for k in ks)
            ch = [abs(st[k]["change"]) for k in ks[1:]]
            last = ch[-1] / st[ks[-1]]["photons"]
            shrink = all(ch[i + 1] < ch[i] for i in range(len(ch) - 1))
            ok = ok and fin and shrink and last < 5e-3
            parts.append(f"{v}: photons {st[ks[0]]['photons']:.0f} at {ks[0]} steps, {st[ks[-1]]['photons']:.0f} at {ks[-1]} "
                         f"(changes {', '.join(f'{c:.1f}' for c in ch)}; the last {100 * last:.2f} %), depletion "
                         f"{st[ks[-1]]['depletion_end']:.3f}")
        worst = max(abs(g[v]["steps"][sorted(g[v]["steps"], key=int)[-1]]["change"]) / g[v]["steps"][sorted(g[v]["steps"], key=int)[-1]]["photons"]
                    for v in ("hermitian", "phenomenological"))
        out.append(ValidationResult(key, "strong_coupling_converges_in_the_step", bool(ok), worst,
                                    "finite at every step count; the change of the photons shrinks with every halving and is "
                                    "below 0.5 % between 232 and 464 steps per interval",
                                    f"64 times the coupling of cell maxwell-bloch-linear-closure (where the fixed-step integrator gave NaN), {g['hermitian']['n_traj']} "
                                    f"trajectories on one noise path each (brownian_steps): " + "; ".join(parts)))
    else:
        out.append(_missing(key, "gain", "docs/maxwell_bloch_gain.py"))
    return out


# ------------------------------------------------------------------------------------------------------ ionic coherence
_register(BenchmarkDataset(
    key="ionic_coherence_ata",
    paper="Ionic coherence probed by attosecond transient absorption (Goulielmakis et al., Nature 466, 739 (2010); Santra, "
          "Yakovlev, Pfeifer and Loh, Phys. Rev. A 83, 033405 (2011)): Kr+ 4p^-1 fine-structure coherence through the "
          "3d -> 4p^-1 lines",
    year=2026, reference="atto_interferometry.ionic_coherence; manybody.TDCIS (spin-orbital holes); "
                         "docs/ionic_coherence_ata.py (docs/data/ionic_coherence_ata.json)",
    doi="10.1038/nature09212", platform="the perturbative absorption of a free ion's density matrix; krypton by TDCIS at "
                                         "reduced partial-wave cutoffs",
    quantities={"degree_of_coherence": {"value": 0.63, "unit": "", "confidence": "headline",
                                        "note": "the measured degree of coherence of the 4p^-1 j = 3/2, 1/2 pair"}},
    qualitative=["the beat of the 3d -> 4p^-1 lines has the period h / Delta E = 6.2 fs"],
    missing_for_quantitative=["TDCIS of krypton at 750 nm converged in the partial waves beyond l_max 18 (0.015 between 14 and 18: "
                              "records_at_scale/krypton_coherence_converged_in_l_max)"]))


def _ionic_coherence_validator() -> list:
    from ..atto_interferometry.ionic_coherence import (
        coherence_from_beats,
        degree_of_coherence,
        ion_beat_period_fs,
        kr_dipole_setup,
        line_strengths,
        transient_absorption,
    )
    from ..manybody.hartree_fock import hartree_fock
    key = "ionic_coherence_ata"
    out = []
    kr = hartree_fock("Kr", r_max=40.0)
    st = kr_dipole_setup(kr)
    v = [h.label for h in st["valence"]]
    c = [h.label for h in st["core"]]
    a, b = v.index("4p3/2 mj=+1/2"), v.index("4p1/2 mj=+1/2")
    cc = c.index("3d3/2 mj=+1/2")
    so = float(st["E_valence"][b] - st["E_valence"][a])
    T = 2 * math.pi / so
    taus = np.linspace(0.0, 2 * T, 801)
    worst = 0.0
    for g in (0.0, 0.3, 0.63, 1.0):
        p32, p12 = 0.6, 0.4
        rho = np.zeros((len(v), len(v)), complex)
        rho[a, a], rho[b, b] = p32, p12
        rho[a, b] = g * math.sqrt(p32 * p12) * np.exp(0.7j)
        rho[b, a] = np.conj(rho[a, b])
        S = line_strengths(rho, st["E_valence"], st["dipoles"], taus)
        ret = coherence_from_beats(S[:, cc, a], S[:, cc, b], taus, so)
        worst = max(worst, abs(ret["g"] - g), abs(degree_of_coherence(rho, a, b) - g))
    out.append(ValidationResult(key, "beat_depths_retrieve_the_degree_of_coherence", bool(worst < 1e-10), worst, "< 1e-10",
                                "the depths of the two lines that share the core state 3d_3/2 (m = +1/2) give g = sqrt(m_I m_J) "
                                "whatever the dipoles, for g = 0, 0.3, 0.63, 1 (populations 0.6 and 0.4, two beat periods in 800 "
                                f"delays, a fit at the beat frequency); the one-electron dipole <4p|r|3d> of Hartree-Fock krypton {st['radial']:.4f} bohr"))
    rho = np.zeros((len(v), len(v)), complex)
    rho[a, a], rho[b, b] = 0.6, 0.4
    rho[a, b] = rho[b, a] = 0.63 * math.sqrt(0.24)
    w = np.linspace(st["E_core"][cc] - st["E_valence"][b] - 0.02, st["E_core"][cc] - st["E_valence"][a] + 0.02, 600)
    tt = np.linspace(0.0, 3 * T, 96, endpoint=False)
    sig = transient_absorption(rho, st["E_valence"], st["E_core"], st["dipoles"], w, tt, gamma=0.088 / 27.211386245988)
    line = sig[:, int(np.argmin(np.abs(w - (st["E_core"][cc] - st["E_valence"][b]))))]
    F = np.abs(np.fft.rfft(line - line.mean()))
    period = 3 * T / int(np.argmax(F)) * 2.4188843265857e-2
    pf = ion_beat_period_fs(so)
    out.append(ValidationResult(key, "absorption_beats_with_the_fine_structure_period", bool(abs(period / pf - 1) < 1e-6), period,
                                f"h / Delta E = {pf:.3f} fs",
                                f"the cross-section at the 3d_3/2 <- 4p_1/2^-1 line over three beat periods (core width 88 meV): its "
                                f"Fourier peak at {period:.3f} fs"))
    d = _data("ionic_coherence_ata.json")
    runs = {k: v_ for k, v_ in d.items() if k.startswith("kr_")}
    if runs:
        txt = "; ".join(f"l_max {r['l_max']} {r['coupling']}: g = {r['g_m_half']:.3f} (retrieved {r['retrieval']['g']:.3f}), "
                        f"rho(1/2)/rho(3/2) = {r['ratio_j12_over_j32']:.3f}" for r in sorted(runs.values(), key=lambda r: (r["l_max"], r["coupling"])))
        ok = all(abs(r["retrieval"]["g"] - r["g_m_half"]) < 1e-4 for r in runs.values())
        full = sorted((r for r in runs.values() if r["coupling"] == "full"), key=lambda r: r["l_max"])
        conv = ""
        if len(full) >= 2:
            a, b = full[-2], full[-1]
            conv = (f".  With the full coupling g moves by {abs(b['g_m_half'] - a['g_m_half']):.3f} from l_max {a['l_max']} to "
                    f"{b['l_max']} and lies {abs(b['g_m_half'] - 0.63):.3f} from the measured 0.63, while the populations' ratio "
                    f"moves by {100 * abs(b['ratio_j12_over_j32'] / a['ratio_j12_over_j32'] - 1):.0f} % and the ionization by "
                    f"{100 * abs(b['ionization'] / a['ionization'] - 1):.0f} %: the converged ratio, the energy cut and the focal "
                    "average are the comparisons of records_at_scale; without the coupling g is "
                    + ", ".join(f"{r['g_m_half']:.3f}" for r in runs.values() if r["coupling"] == "none"))
        out.append(ValidationResult(key, "tdcis_krypton_coherence_documented", bool(ok), float(full[-1]["g_m_half"] if full else max(r["g_m_half"] for r in runs.values())),
                                    "documented: TDCIS's ion and the retrieval from its beats agree (the measured g is 0.63)",
                                    "krypton, 750 nm, 1.5e14 W/cm^2, four-cycle sin^2 (3.6 fs intensity FWHM), the 4p spin-orbital "
                                    "holes: " + txt + conv))
    else:
        out.append(_missing(key, "kr", "docs/ionic_coherence_ata.py"))
    return out


# ------------------------------------------------------------------------------------------------------- QED mode chain
_register(BenchmarkDataset(
    key="qed_mode_chain", library_record=True,
    paper="Many quantized harmonic modes as a matrix product state: the star of modes mapped to a chain, "
          "propagated by two-site TDVP",
    year=2026, reference="qedhhg.MultimodeQEDChain, tensornet; Chin, Rivas, Huelga and Plenio, J. Math. "
                         "Phys. 51, 092109 (2010); docs/qed_mode_chain.py (docs/data/qed_mode_chain.json)",
    doi="", platform="the neon model atom of qedhhg.harmonic_modes (80 bohr, dx 0.4), 800 nm, 1e14 W/cm^2, two-cycle pulses",
    quantities={}, qualitative=["the photon state given the electron's ground state, the definition of harmonic_modes"],
    missing_for_quantitative=[]))


def _qed_chain_validator() -> list:
    from ..qedhhg.mode_chain import chain_mapping
    key = "qed_mode_chain"
    out = []
    w = 0.057 * np.arange(3, 67, 2)
    c = 0.015 * np.sqrt(w / 2)
    ch = chain_mapping(w, c)
    Q = ch["Q"]
    dev = max(ch["residual"], float(np.abs(Q.T @ Q - np.eye(w.size)).max()),
              float(np.abs(Q.T @ c - np.eye(w.size)[0] * np.linalg.norm(c)).max()))
    out.append(ValidationResult(key, "chain_mapping_is_exact", bool(dev < 1e-12), dev, "< 1e-12",
                                "32 modes (H3-H65): Q^T diag(omega) Q is the tridiagonal chain, Q orthogonal, and the coupling "
                                "vector is |c| times the first chain mode"))
    d = _data("qed_mode_chain.json")
    dn = d.get("dense")
    if dn:
        cuts = sorted(int(k.split("_")[1]) for k in dn if k.startswith("cut_"))
        worst, star = 0.0, {}
        for cut in cuts:
            r = dn[f"cut_{cut}"]
            for q in ("n", "coherent", "G"):
                a, b = np.asarray(r["mps"][q]), np.asarray(r["chain"][q])
                worst = max(worst, float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))))
            star[cut] = float(np.max(np.abs(np.asarray(r["chain"]["n"]) / np.asarray(r["star"]["n"]) - 1)))
        out.append(ValidationResult(key, "mps_is_the_dense_chain", bool(worst < 1e-6), worst, "< 1e-6 (relative)",
                                    f"three modes (H3-H7), 60 electron states, Fock cutoffs {cuts[0]}-{cuts[-1]}: the MPS without "
                                    "truncation against the same chain evolved densely (photon numbers, coherent photons, "
                                    "two-photon correlations)"))
        tr = [np.asarray(dn[f"cut_{c_}"]["mps"]["traced_n"]) for c_ in cuts]
        grow = float(np.max(tr[-1] / tr[0]))
        top = cuts[-1]
        falls = all(star[b] < star[a] for a, b in zip(cuts, cuts[1:]))
        out.append(ValidationResult(key, "chain_photon_numbers_match_the_star", bool(top >= 4 and falls and star[top] < 1e-4),
                                    star[top], "the difference falls with the Fock cutoff and is < 1e-4 at cutoff 4",
                                    "the photon numbers given the electron's ground state, chain against the star in the original "
                                    "modes, two truncations of one Hamiltonian that meet as the cutoff grows: "
                                    + ", ".join(f"{star[c_]:.1e} at cutoff {c_}" for c_ in cuts)
                                    + f".  Traced over the electron they grow {grow:.1f}-fold from cutoff {cuts[0]} to {top} (the "
                                    f"length-gauge dressing of the excited electron), so the module reports the conditioned photon "
                                    f"state, the definition of harmonic_modes"))
        ts = dn["time_step"]["steps"]
        nn = [np.asarray(ts[k]["n"], float) for k in ("0.1", "0.05", "0.025")]
        e = [ts[k]["err"] for k in ("0.1", "0.05", "0.025")]
        ratios = np.abs(nn[1] - nn[0]) / np.abs(nn[2] - nn[1])
        out.append(ValidationResult(key, "tdvp_converges_at_second_order", bool(np.all((ratios > 3.0) & (ratios < 5.0))),
                                    float(np.min(ratios)), "the change of every photon number shrinks four-fold when the step halves",
                                    "the photon numbers at dt = 0.1, 0.05 and 0.025: the changes between successive steps shrink by "
                                    + ", ".join(f"{x:.2f}" for x in ratios) + " (H3, H5, H7); against the dense chain at dt 0.0125 "
                                    f"(itself second order) the errors are {e[0]:.1e}, {e[1]:.1e}, {e[2]:.1e}"))
    else:
        out.append(_missing(key, "dense", "docs/qed_mode_chain.py"))
    hm = d.get("harmonic_modes")
    if hm:
        ref = hm["harmonic_modes"]["10"]
        ch10 = hm["chain"]["10,10"]
        dn_ = float(np.max(np.abs(np.asarray(ch10["n"]) / np.asarray(ref["n"]) - 1)))
        dG = float(np.max(np.abs(np.asarray(ch10["G"]) / np.asarray(ref["G"]) - 1)))
        dR = abs(ch10["R"] / ref["R"] - 1)
        c33 = hm["chain"]["3,3"]
        dG33 = float(np.max(np.abs(np.asarray(c33["G"]) / np.asarray(ref["G"]) - 1)))
        out.append(ValidationResult(key, "two_modes_reproduce_harmonic_modes", bool(dn_ < 1e-4 and dG < 1e-2 and dR < 1e-2), dG,
                                    "photon numbers within 1e-4, two-photon correlations and R within 1 %",
                                    f"H3 and H5 against HarmonicModeQED (the reference's grid propagator, fourth-order Trotter, its "
                                    f"absorber off), Fock cutoff 10: chain cutoffs (10, 10) give the photon numbers within {dn_:.1e}, "
                                    f"G within {100 * dG:.2f} % and R = {ch10['R']:.4f} against {ref['R']:.4f}; with (3, 3) G is "
                                    f"{100 * dG33:.1f} % off: the first chain modes carry the dressing of the far electron and need "
                                    f"larger cutoffs than a star (``fock_cutoff`` takes one per chain mode)"))
        dk = hm["dark"]
        before, after = dk["finite_difference"]["1e+08"], dk["stationary"]["1e+08"]
        ok = max(after) < 1e-15 and before[1] > 1e-10
        out.append(ValidationResult(key, "harmonic_modes_radiates_nothing_without_a_drive", bool(ok), float(max(after)),
                                    "< 1e-15 photons at 1e8 W/cm^2",
                                    f"HarmonicModeQED at 1e8 W/cm^2: H3 and H5 hold {after[0]:.1e} and {after[1]:.1e} photons from the "
                                    f"stationary ground state, against {before[0]:.1e} and {before[1]:.1e} from the finite-difference "
                                    f"ground state of one mode's self-energy, 4 % of H5's driven value"))
    else:
        out.append(_missing(key, "harmonic_modes", "docs/qed_mode_chain.py"))
    wk = d.get("weak")
    if wk and "deviation" in wk.get("0.1", {}) and "coherent_traced" in wk.get("0.1", {}):
        d2, d1, d05 = (np.abs(np.asarray(wk[k]["deviation"])) for k in ("0.2", "0.1", "0.05"))
        ratio = float(np.median(d2 / d1))
        ok = 3.0 < ratio < 5.0 and float(d05.max()) < 1e-3
        out.append(ValidationResult(key, "weak_coupling_gives_the_classical_current", bool(ok), ratio,
                                    "the deviation falls as s^2 (ratio 4 when s halves); below 1e-3 at s = 0.05",
                                    f"the coherent amplitudes <a_n> of H3-H7 against the classical current of the electron alone: "
                                    f"{100 * d2.max():.2f} % at s = 0.2, {100 * d1.max():.2f} % at 0.1, {100 * d05.max():.3f} % at 0.05"))
    else:
        out.append(_missing(key, "weak", "docs/qed_mode_chain.py"))
    mn = d.get("many")
    if mn and "0.1" in mn and "32" in mn["0.1"]:
        r16, r32 = np.asarray(mn["0.1"]["16"]["n"][:4]), np.asarray(mn["0.1"]["32"]["n"][:4])
        conv = float(np.max(np.abs(r16 / r32 - 1)))
        cl = np.asarray(mn["0.1"]["classical"][:4])
        coh = np.asarray(mn["0.1"]["32"]["coherent"][:4])
        dcl = float(np.max(np.abs(coh / cl - 1)))
        out.append(ValidationResult(key, "sixteen_modes_converge_in_the_bond_dimension", bool(conv < 3e-3), conv,
                                    "H3-H9 within 3e-3 between bond dimensions 16 and 32",
                                    f"sixteen modes (H3-H33), 40 electron states, s = 0.1: discarded weight "
                                    f"{mn['0.1']['16']['discarded']:.1e} and {mn['0.1']['32']['discarded']:.1e}; the coherent photons "
                                    f"of H3-H9 within {100 * dcl:.1f} % of the classical current"))
        if "1.0" in mn and "16" in mn["1.0"]:
            Dk = "32" if "32" in mn["1.0"] else "16"
            a = np.asarray(mn["1.0"][Dk]["coherent"][0]) / np.asarray(mn["1.0"]["classical"][0]) - 1
            a01 = np.asarray(mn["0.1"]["32"]["coherent"][0]) / np.asarray(mn["0.1"]["classical"][0]) - 1
            out.append(ValidationResult(key, "sixteen_modes_react_back_on_the_electron", bool(a > 0.1), float(a),
                                        "documented: the back-action of sixteen modes at the model's coupling",
                                        f"H3's coherent photons against the classical current of the electron alone (with the sixteen "
                                        f"modes' self-energy): {100 * a01:+.1f} % at s = 0.1 and {100 * a:+.0f} % at s = 1 (bond "
                                        f"dimension {Dk}): at the model's coupling the modes act back on the electron that drives them"))
    else:
        out.append(_missing(key, "many", "docs/qed_mode_chain.py"))
    return out


# -------------------------------------------------------------------------------------------------------- vibronic SiH4
_register(BenchmarkDataset(
    key="vibronic_sih4",
    paper="Matselyukh, Despré, Golubev, Kuleff and Wörner, 'Decoherence and revival in attosecond charge migration driven "
          "by non-adiabatic dynamics', Nature Physics 18, 1206 (2022) (arXiv:2110.00357): the B-C coherence of silane in a "
          "vibronic-coupling model",
    year=2022, reference="manybody.vibronic; docs/vibronic_sih4.py (docs/data/vibronic_sih4.json); the "
                         "EOM-CCSD scans of the independent-code runs", doi="10.1038/s41567-022-01690-0",
    platform="the vibronic-coupling model of the T2 states B (2t2^-1 4a1) and C (2t2^-1 5a1) of SiH4 fitted to "
             "EOM-CCSD/aug-cc-pVDZ along one direction per mode type; nine modes as a matrix product state",
    quantities={"beat_period": {"value": "1.31-1.39", "unit": "fs", "confidence": "headline",
                                "note": "the measured period of the B-C charge-migration beat"},
                "decoherence_time": {"value": "<= 15", "unit": "fs", "confidence": "headline",
                                     "note": "the measured decay of the B-C coherence"},
                "revival_time": {"value": "40-55", "unit": "fs", "confidence": "headline",
                                 "note": "the measured revival of the B-C coherence"}},
    qualitative=["the Jahn-Teller couplings of B and C are those of their common 2t2 hole"],
    missing_for_quantitative=["the paper's 15 states (the dark T1 state A, populated from B within 7 fs) and its quadratic "
                              "couplings from EOM-CCSD/aug-cc-pVTZ"]))


def _vibronic_validator() -> list:
    from ..manybody.nuclear_motion import decoherence_times
    from ..manybody.vibronic import VibronicModel, oscillator_operators, t2_coupling_matrices
    key = "vibronic_sih4"
    out = []
    rng = np.random.default_rng(3)
    lin = rng.normal(size=(3, 3, 3)) * 0.01
    quad = rng.normal(size=(3, 3, 3)) * 0.004
    m = VibronicModel(np.array([0.0, 0.02, 0.05]), np.array([0.01, 0.007, 0.004]), lin + lin.transpose(0, 2, 1),
                      quad + quad.transpose(0, 2, 1))
    W, lay = m.mpo([5, 4, 6])
    H = W.dense().toarray()
    dims, e = lay["dims"], lay["electronic"]

    def emb(d: dict) -> np.ndarray:
        mats = [np.eye(x) for x in dims]
        for j, o in d.items():
            mats[j] = o
        outm = mats[0]
        for x in mats[1:]:
            outm = np.kron(outm, x)
        return outm
    Hd = emb({e: np.diag(m.energies)})
    for k in range(3):
        j = lay["mode_site"][k]
        ops = oscillator_operators(lay["n_basis"][k])
        Hd = Hd + emb({j: m.omega[k] * (ops["number"] + 0.5 * np.eye(lay["n_basis"][k]))}) + emb({j: ops["q"], e: m.linear[k]}) \
            + emb({j: ops["q2"], e: 0.5 * m.quadratic[k]})
    dev = float(np.abs(H - Hd).max())
    out.append(ValidationResult(key, "mpo_is_the_vibronic_hamiltonian", bool(dev < 1e-14), dev, "< 1e-14",
                                "three states, three modes, every coupling: the MPO (tensornet.SumOfProductsMPO, the electronic site "
                                "coupled to every mode) against the Hamiltonian built from Kronecker products"))
    lin = np.zeros((2, 2, 2))
    quad = np.zeros((2, 2, 2))
    lin[0], lin[1] = np.diag([0.0, 0.004]), np.diag([0.001, -0.002])
    quad[0], quad[1] = np.diag([0.0, -0.002]), np.diag([0.0, 0.001])
    dm = VibronicModel(np.array([0.0, 0.1]), np.array([0.01, 0.006]), lin, quad)
    t = np.linspace(0.0, 3000.0, 31)
    r = dm.propagate(np.array([1.0, 1.0]) / math.sqrt(2), t, n_basis=24, method="dense")
    D = dm.harmonic_surfaces().overlap(0, 1, t, n_basis=80)
    dh = float(np.abs(r["rho"][:, 0, 1] / 0.5 - D).max())
    out.append(ValidationResult(key, "diagonal_model_is_the_harmonic_layer", bool(dh < 1e-10), dh, "< 1e-10",
                                "two states, two modes with gradients and curvature changes only: the coherence of the dense "
                                "vibronic propagation against nuclear_motion.HarmonicSurfaces (each mode's overlap by "
                                "diagonalization in its own basis, an independent computation)"))
    jt = VibronicModel(np.zeros(3), np.full(3, 0.01), np.array([0.006 * A for A in t2_coupling_matrices("t2")]))
    t = np.linspace(0.0, 1200.0, 13)
    rd = jt.propagate(np.array([0.0, 0.0, 1.0]), t, n_basis=8, method="dense")
    rs = jt.propagate(np.array([0.0, 0.0, 1.0]), t, n_basis=8, method="mps", max_bond=40, n_steps=16)
    dm_ = float(np.abs(rs["rho"] - rd["rho"]).max())
    out.append(ValidationResult(key, "mps_follows_the_dense_vector", bool(dm_ < 1e-6), dm_, "< 1e-6",
                                f"a T2 state's components coupled to a t2 mode (Jahn-Teller, F/omega = 0.6), eight functions per "
                                f"mode: two-site TDVP (16 steps per interval) against the dense vector; the pumped component keeps "
                                f"{rd['rho'][-1, 2, 2].real:.3f} of its population"))
    d = _data("vibronic_sih4.json")
    par = d.get("parameters")
    if par:
        rows, ok = [], True
        for name in ("e_bend", "t2_bend", "t2_stretch"):
            mm = par["modes"][name]
            ratio = mm["F_ratio_C_over_B"]
            signs = [x for x in mm["relative_sign"] if x is not None]
            ok = ok and 0.9 < ratio < 1.1 and all(x > 0 for x in signs)
            rows.append(f"{name.replace('_', ' ')} F_B {mm['B']['F_ev']:.3f} eV, F_C {mm['C']['F_ev']:.3f} eV (C/B {ratio:.3f}, "
                        f"F/omega {mm['B']['F_ev'] / mm['omega_ev']:.2f})")
        a1 = par["modes"]["a1_stretch"]
        out.append(ValidationResult(key, "jahn_teller_couplings_are_the_holes", bool(ok), max(abs(par["modes"][n]["F_ratio_C_over_B"] - 1) for n in ("e_bend", "t2_bend", "t2_stretch")),
                                    "documented: the Jahn-Teller constants of B and C within 10 % of each other, of one sign "
                                    "(the splittings paired by the hole orbital)",
                                    "; ".join(rows) + f"; the a1 stretch: gradients {a1['B']['kappa_ev']:.3f} and {a1['C']['kappa_ev']:.3f} eV, "
                                    f"curvature changes {a1['B']['gamma_ev']:.3f} and {a1['C']['gamma_ev']:.3f} eV.  The splitting comes "
                                    "from the 2t2 hole both states share; the 4a1 and 5a1 particles (a1) add none"))
    else:
        out.append(_missing(key, "parameters", "docs/vibronic_sih4.py"))
    g = d.get("groups")
    if g:
        best = {"a1_stretch": "24", "e_bend": "36", "t2_bend": "24", "t2_stretch": "14"}
        mins = {n: g[n][best[n]]["min_abs_C"] for n in best}
        ok = min(mins[n] for n in ("e_bend", "t2_bend", "t2_stretch")) > 0.75 and np.isfinite(g["a1_stretch"][best["a1_stretch"]]["decoherence_fs"])
        out.append(ValidationResult(key, "shared_hole_keeps_the_coherence", bool(ok), min(mins[n] for n in ("e_bend", "t2_bend", "t2_stretch")),
                                    "the degenerate modes alone keep |C| above 0.75 over 80 fs; the a1 stretch alone decoheres B and C",
                                    f"the linear vibronic model one mode type at a time (dense; 0-80 fs): the smallest |C| "
                                    f"{mins['e_bend']:.3f} (e bend), {mins['t2_bend']:.3f} (t2 bend), {mins['t2_stretch']:.3f} (t2 "
                                    f"stretch), {mins['a1_stretch']:.3f} (a1 stretch: below 1/e at "
                                    f"{g['a1_stretch'][best['a1_stretch']]['decoherence_fs']:.1f} fs, the next maximum at "
                                    f"{g['a1_stretch'][best['a1_stretch']]['revival_fs']:.1f} fs); identical constants keep |C| = 1 exactly "
                                    f"(tests/test_vibronic.py); the a1 stretch alone is the harmonic layer within "
                                    f"{g['a1_stretch']['harmonic_layer_dev']:.1e}"))
        bdev = max(g[n]["basis_dev"] for n in best)
        out.append(ValidationResult(key, "mode_groups_converged_in_the_basis", bool(bdev < 1e-2), bdev, "|C| within 1e-2 between two basis sizes",
                                    "; ".join(f"{n.replace('_', ' ')} {g[n]['basis_dev']:.1e}" for n in best)))
    else:
        out.append(_missing(key, "groups", "docs/vibronic_sih4.py"))
    dg = d.get("degenerate")
    if dg:
        bs = [str(b) for b in dg["bonds"]]
        out.append(ValidationResult(key, "degenerate_modes_converged_in_the_bond_dimension", bool(dg["bond_dev"] < 2e-2), dg["bond_dev"],
                                    f"|C_deg| within 2e-2 between bond dimensions {bs[-2]} and {bs[-1]}",
                                    f"the eight e and t2 modes together (bases {dg[bs[-1]]['n_basis']}), two-site TDVP, 0-80 fs: the "
                                    f"smallest |C_deg| {dg[bs[-1]]['min_abs_C']:.3f}; discarded weight "
                                    + ", ".join(f"{dg[b]['discarded']:.1e} (D {b})" for b in bs)))
    else:                       # the eight modes together ran on a cluster (the convergence-partner runs)
        out.append(ValidationResult(key, "degenerate_modes_converged_in_the_bond_dimension", False, 0.0,
                                    "|C_deg| within 2e-2 between bond dimensions 48 and 64",
                                    "the eight e and t2 modes together as one MPS (two-site TDVP, bond dimensions 32, 48 and 64, "
                                    "0-80 fs) ran on a cluster: silane_vibronic_coherence/degenerate_modes_converged_at_bond_64 "
                                    "(docs/long_runs/2026-11-29_convergence_partners); the record's other checks take the mode "
                                    "groups one at a time"))
    if g:
        pr = g["product"]
        tf = np.linspace(0.0, 80.0, len(pr["abs_C"]))
        a1c = np.asarray(g["a1_stretch"]["24"]["abs_C"])
        deg = np.ones_like(a1c)
        for n_, nb_ in (("e_bend", "36"), ("t2_bend", "24"), ("t2_stretch", "14")):
            deg = deg * np.asarray(g[n_][nb_]["abs_C"])
        at15 = float(np.interp(15.0, tf, a1c))
        deg15 = float(np.interp(15.0, tf, deg))
        joint = ""
        if dg:
            cj = np.asarray(dg[str(dg["bonds"][-1])]["abs_C"])
            tj = np.asarray(dg[str(dg["bonds"][-1])]["t_fs"])
            full = np.interp(tf, tj, cj) * a1c
            dt_ = decoherence_times(tf, full.astype(complex))
            joint = (f"; with the eight degenerate modes together (bond dimension {dg['bonds'][-1]}): decoherence "
                     f"{dt_['decoherence']:.1f} fs, the next maximum {dt_['revival']:.1f} fs")
        meas = (f"the B and C model: the beat {g['a1_stretch']['24']['beat_fs']:.3f} fs (EOM-CCSD/aug-cc-pVDZ's gap; measured "
                f"1.31-1.39).  The a1 stretch couples through the identity on each state's components and commutes with the "
                f"rest, so C(t) = C_a1(t) C_deg(t) exactly (tests/test_vibronic.py): C_a1 falls below 1/e at "
                f"{g['a1_stretch']['24']['decoherence_fs']:.1f} fs (|C_a1| = {at15:.3f} at 15 fs) and peaks again at "
                f"{g['a1_stretch']['24']['revival_fs']:.1f} fs; the product of the three degenerate mode types computed apart, "
                f"for C_deg, is {deg15:.3f} at 15 fs and at least {float(deg.min()):.3f} over 80 fs, so C(t) decoheres at "
                f"{pr['decoherence_fs']:.1f} fs (measured: within 15) and peaks at {pr['revival_fs']:.1f} fs (measured revival "
                f"40-55){joint}.  To decohere within 15 fs C_deg would have to fall below {1 / (math.e * at15):.2f} by then: "
                "the Jahn-Teller couplings of B and C are those of their common hole, and the measured decoherence needs what "
                "the B-C model leaves out, the population of B moving to the dark state A within 7 fs (the paper's 15 states); "
                "the eight degenerate modes together are the comparison "
                "silane_vibronic_coherence/degenerate_modes_converged_at_bond_64")
        out.append(ValidationResult(key, "vibronic_model_against_the_measurement",
                                    bool(pr["decoherence_fs"] <= 15.0 and 40.0 <= pr["revival_fs"] <= 55.0), float(pr["decoherence_fs"]),
                                    "the B-C model decoheres within the measured 15 fs and revives within the measured 40-55 fs",
                                    meas))
    return out


_VALIDATORS = {"tdse3d_kernels_and_fields": _kernels_and_fields_validator, "trajectory_estimators": _trajectory_estimators_validator,
               "vector_tdcis": _tdcis_vector_validator, "maxwell_bloch_cascade_domain": _mb_domain_validator,
               "ionic_coherence_ata": _ionic_coherence_validator, "qed_mode_chain": _qed_chain_validator,
               "vibronic_sih4": _vibronic_validator}

_CF = dict(kind="analytic", parameter_source="n/a")
KERNELS_CASCADES_META = {
    ("tdse3d_kernels_and_fields", "fast_velocity_kernel_is_bit_identical"): _CF,
    ("tdse3d_kernels_and_fields", "velocity_kernel_timing_documented"): dict(kind="signature", parameter_source="documented (a measured timing)"),
    ("tdse3d_kernels_and_fields", "xp_batch_matches_the_numba_batch"): _CF,
    ("tdse3d_kernels_and_fields", "cyclic_reduction_solves_the_crank_nicolson_systems"): _CF,
    ("tdse3d_kernels_and_fields", "parallel_two_colour_matches_the_linear_solver"): _CF,
    ("tdse3d_kernels_and_fields", "orthogonal_two_colour_selection_rules"): dict(kind="signature", parameter_source="chosen: 5e-3 and 5e-2 at 10 cycles; the dynamical symmetry"),
    ("tdse3d_kernels_and_fields", "weak_second_colour_gives_first_order_even_harmonics"): dict(kind="analytic", parameter_source="chosen: 2 % (first order in the second colour)"),
    ("tdse3d_kernels_and_fields", "bsv_two_photon_peak_enhancement"): dict(kind="analytic", parameter_source="chosen: 2 % (the perturbative moment ratio)"),
    ("tdse3d_kernels_and_fields", "bsv_electron_number_bunching"): dict(kind="analytic", parameter_source="chosen: 2 % (the perturbative moment ratio)"),
    ("tdse3d_kernels_and_fields", "bsv_quadrature_converged_in_the_nodes"): dict(kind="signature", parameter_source="chosen: 1e-3"),
    ("trajectory_estimators", "twin_beam_and_unequal_weight_estimators_are_unbiased"): _CF,
    ("trajectory_estimators", "stratified_and_qmc_importance_reduce_the_spread"): dict(kind="signature", parameter_source="chosen: 0.1 and 0.2"),
    ("trajectory_estimators", "equal_weight_draws_unchanged"): _CF,
    ("vector_tdcis", "z_field_is_the_m_conserving_tdcis"): _CF,
    ("vector_tdcis", "helicities_are_mirror_images"): _CF,
    ("vector_tdcis", "circular_field_is_the_3d_tdse"): dict(kind="reference", parameter_source="independent method: the 3D TDSE in all (l, m) (tdse3d.polarized), its split-step order"),
    ("vector_tdcis", "argon_bell_value_reduced_documented"): dict(kind="signature", parameter_source="documented (converged: 0.05 and 10 %)"),
    ("maxwell_bloch_cascade_domain", "hermitian_noise_is_exact_for_one_emitter"): dict(kind="reference", parameter_source="independent method: the exact cascaded master equation (cascaded_exact)"),
    ("maxwell_bloch_cascade_domain", "hermitian_cascade_excess_is_not_the_step"): dict(kind="signature", parameter_source="documented domain: three standard errors"),
    ("ionic_coherence_ata", "beat_depths_retrieve_the_degree_of_coherence"): _CF,
    ("ionic_coherence_ata", "absorption_beats_with_the_fine_structure_period"): _CF,
    ("maxwell_bloch_cascade_domain", "strong_coupling_converges_in_the_step"): dict(kind="signature", parameter_source="chosen: 0.5 % (the step error of the photons)"),
    ("vibronic_sih4", "mpo_is_the_vibronic_hamiltonian"): _CF,
    ("vibronic_sih4", "diagonal_model_is_the_harmonic_layer"): dict(kind="reference", parameter_source="independent method: nuclear_motion.HarmonicSurfaces"),
    ("vibronic_sih4", "mps_follows_the_dense_vector"): _CF,
    ("vibronic_sih4", "jahn_teller_couplings_are_the_holes"): dict(kind="signature", parameter_source="documented: 10 % (the EOM-CCSD scans of the independent-code runs)"),
    ("vibronic_sih4", "shared_hole_keeps_the_coherence"): dict(kind="signature", parameter_source="chosen: 0.75"),
    ("vibronic_sih4", "mode_groups_converged_in_the_basis"): dict(kind="signature", parameter_source="chosen: 1e-2"),
    ("vibronic_sih4", "degenerate_modes_converged_in_the_bond_dimension"): dict(kind="signature", parameter_source="chosen: 2e-2"),
    ("vibronic_sih4", "vibronic_model_against_the_measurement"): dict(kind="signature", parameter_source="documented (Matselyukh et al. 2022)"),
    ("qed_mode_chain", "chain_mapping_is_exact"): _CF,
    ("qed_mode_chain", "mps_is_the_dense_chain"): _CF,
    ("qed_mode_chain", "chain_photon_numbers_match_the_star"): dict(kind="analytic", parameter_source="chosen: 1e-4 (two truncations of one Hamiltonian)"),
    ("qed_mode_chain", "tdvp_converges_at_second_order"): _CF,
    ("qed_mode_chain", "two_modes_reproduce_harmonic_modes"): dict(kind="reference", parameter_source="independent method: the grid propagator of qedhhg.harmonic_modes (fourth-order Trotter)"),
    ("qed_mode_chain", "harmonic_modes_radiates_nothing_without_a_drive"): dict(kind="signature", parameter_source="chosen: 1e-15 (the stationary ground state)"),
    ("qed_mode_chain", "weak_coupling_gives_the_classical_current"): _CF,
    ("qed_mode_chain", "sixteen_modes_converge_in_the_bond_dimension"): dict(kind="signature", parameter_source="chosen: 3e-3"),
    ("qed_mode_chain", "sixteen_modes_react_back_on_the_electron"): dict(kind="signature", parameter_source="documented"),
    ("ionic_coherence_ata", "tdcis_krypton_coherence_documented"): dict(kind="signature", parameter_source="documented: reduced partial-wave cutoffs; the measured 0.63 (Goulielmakis et al. 2010) is the cluster's comparison"),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of this module."""
    validators.update(_VALIDATORS)
    meta.update(KERNELS_CASCADES_META)
