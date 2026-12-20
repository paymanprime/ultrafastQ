# SPDX-License-Identifier: MIT
"""Write docs/capabilities.md from ``benchmarks.failure_classes`` and ``benchmarks.limits``.

    PYTHONPATH=src python tools/gen_capabilities.py

The page lists what does not work as a feature: the checks of the validation suite that fail until a requested long
run returns (none in this release), the limits of validity (the comparisons outside the documented domain of what they test, which the suite
reports beside its checks), the comparisons with independent codes that need data their authors hold, and the inputs
the library does not have.  Every other check passes; ``tests/test_failure_classes.py`` holds the page to the tables."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

UNAVAILABLE = [
    ("SAE model potential of krypton (`tdse3d`)",
     "no published parameters of the Tong-Lin form are in the library (Tong and Lin 2005 give H, He, Ne, Ar, Rb, Ne+ and "
     "Ar+); the scenario layer refuses a 3D run of krypton, and krypton's runs use Hartree-Fock and TDCIS (`manybody`)"),
    ("Xe parameters of `tdse3d.TongLin`",
     "the form of Tong and Lin 2005 but not from that paper (its source is not traced); the computed valence level meets "
     "the ionization potential within 1.5 mHa (record tdse3d_saturation)"),
    ("tRecX's haCC as the independent code of cell molecular-channels-trecx (molecular channels)",
     "haCC needs COLUMBUS data of He, N2 and CO that are not public; the library's channels are checked against TDCIS"),
    ("RMT's semi-relativistic inner region (argon's Bell test)",
     "needs R-matrix I, distributed by its authors with a password; the Bell test runs on the library's circular-field "
     "TDCIS instead (record vector_tdcis)"),
    ("SiH4's fifteen-state vibronic model of Matselyukh et al.",
     "the library has the vibronic engine (`manybody.vibronic`) and the B-C model fitted to the EOM-CCSD scans of the independent-code runs (record "
     "vibronic_sih4); the dark state A and the quadratic couplings at EOM-CCSD/aug-cc-pVTZ are not computed"),
    ("the scenario driver kind `pump_plus_bsv_seed` (a coherent pump with a BSV seed)",
     "the scenario layer describes it, but it is not a library driver: `build()` raises NotImplementedError and "
     "`viz.explain` draws both panels as not implemented; the driver kind `two_colour` carries the statistics on the "
     "first colour, with a classical second colour"),
]

# The documented limits of models and questions that pass their own checks: found while the tutorials were written,
# fixed where they could be fixed, and stated here where they could not. Each row says what the limit is and what to use
# instead; the tutorials do not present these as features.
LIMITS = [
    ("question `ensemble_cutoff` (the ensemble's -25 dB end)",
     "the Monte Carlo over shots is not converged at the default 128 shots: single answers spread by 2.6 harmonic orders "
     "over seeds, and the standard error at 256 shots is 1.2 orders against the 0.5-order tolerance (the stored "
     "certificate's verdict is marginal). Quote the spread, or raise `n_samples` (the error falls as 1/sqrt(n): about "
     "1,600 shots for 0.5 orders)"),
    ("the default node scheme of the experiment layer (`experiment.set_node_scheme`, stratified)",
     "CDF-midpoint strata converge slowly for moments dominated by a heavy tail: for single-mode BSV, g2 is 19, 8 and 3 % "
     "low at 8, 32 and 128 nodes and <I^4> 39 % low at 64, and the -25 dB end of a broad law is not converged at 8-32 "
     "nodes. Use `set_node_scheme(\"gauss\")` (Gauss-Laguerre nodes of the gamma law, exact for polynomial moments up to "
     "order 2n - 1), `estimator=\"importance\"` with `end_with_uncertainty` for the end, or the question layer's "
     "certificates, which repeat an answer with twice the nodes"),
    ("`qedhhg.CylindricalHarmonicQED`",
     "two optical cycles cost 33-107 s on small grids, and the Cauchy-Schwarz ratio at two quanta is not converged on "
     "them (R about 6). For photon correlations use the one-dimensional QED propagators (`qedhhg.harmonic_modes`, "
     "`qedhhg.mode_chain`); the cylindrical electron is compared with the 3D TDSE on its own"),
    ("`channels.StochasticChannel.mean_channel`",
     "the Gaussian channel with the averaged X and Y keeps neither the second nor the fourth moments of the mixture and "
     "can be unphysical (the GAWBS example of its docstring). Use `channels.propagate`, whose `MixtureMoments` are exact"),
    ("`open_systems.evolve_trajectories` (quantum trajectories)",
     "first-order bias in the time step: at dt = 0.05/Gamma only 86 % of the decay times fall within two standard errors "
     "of the exact law. Use dt <= 0.025/Gamma, or compare two steps"),
    ("`xray_qo.nuclear_eit_spectrum` (the Lambda scheme of nuclear EIT, record rohlsberger2012)",
     "the control coupling Omega is an input: it is not computed from the cavity's layer structure"),
    ("`manybody.TDCASSCF`",
     "beyond the smallest active spaces it is slow on one core (CAS(2,2), L = 2 on 20 bohr: 12 ms per step; CAS(2,5), "
     "L = 3 on 40 bohr: 0.13 s per step; helium's CAS(2,9) with l_max 12 on 80 bohr took 275 hours for 1,310 a.u. at "
     "dt = 0.025 a.u.), and steps that raise the norm by more than 1 % are refused (the records use dt <= 0.2). Its "
     "harmonics are not converged in the active space at CAS(2,9): 2.0 dB from CAS(2,5) at H3-H13 (the limit of "
     "validity tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db)"),
    ("`strong_field.coulomb_quantum_orbits`",
     "the default seed grid is not converged for slow electrons (|p_par| below about 0.55 a.u. in the record's setting); "
     "`seed_check=True` repeats the search on a finer grid and flags the momenta whose orbits change"),
    ("`semiclassical.sfa.spectrum_cutoff(method=\"knee\")`",
     "the knee agrees with I_p + 3.17 U_p within about 10 % for SFA spectra in the tunnelling regime; a 3D TDSE spectrum "
     "of hydrogen near gamma = 1 puts it 11 % above"),
    ("`semiclassical.plateau_knee` on an ensemble spectrum of few nodes",
     "each node has its own knee, and the two-segment fit can jump between them (8 nodes of single-mode BSV: H17.9 at "
     "160 and H72.4 at 240 points per cycle). Use more nodes, or the -25 dB end read against a fixed band "
     "(`semiclassical.sfa.measured_end`, which `experiment.ensemble_convergence` uses for its grid verdict)"),
    ("`applications.forbidden_harmonics.fluctuation_response_linear` (the perturbative route of the forbidden orders)",
     "the expansion of the amplitude to fourth order in the quantum mode's quadratures holds only for small widths: for "
     "gapped graphene under a 0.012 a.u. counter-rotating field its residual is 0.03 at sigma_max = 1e-3 and 0.38 at "
     "2e-3. Read `expansion_valid` (residual below 0.05); beyond it use the Husimi-sampling route "
     "`forbidden_harmonic_spectrum`"),
    ("question `two_centre_minimum` away from the preset's internuclear distance",
     "at R = 1.8 bohr the minimum lies 15 % of the bracket below its k R = pi end (validity marginal): the position does "
     "not follow pi^2/2R^2 between R = 1.8 and 2 bohr, so the certified answer is the preset's"),
    # limits of defaults that stored records use (kern2026, rasputnyi2024) or that no node count fixes
    ("`bsv_source.single_shot_pulse`, `single_shot_ensemble` and `kern2026_preset` (record kern2026)",
     "the default Schmidt amplitudes are complex (thermal), one arm of a twin beam, while Kern et al. measured single-beam "
     "BSV (real amplitudes, global phase 0 or pi, g2 -> 3), and the default preset's statistics are 27.75 and 6.02 fs over "
     "3x10^5 shots, not the 27.2 and 5.5 fs it was fitted to with 300 (400-shot ensembles scatter by 0.3 fs). Pass "
     "`statistics=\"degenerate\"` with `kern2026_preset(\"degenerate\")` (27.20 and 5.47 fs); its participation number, "
     "1.08, is below the measured 1.62 because the measured statistics are those of the 6 % of shots with single-peak "
     "spectra"),
    ("`states.multimode_bsv_pn` (record rasputnyi2024; the photon statistics of a degenerate `drivers.BSVDriver` of "
     "M >= 2 modes)",
     "the bright-limit negative binomial (k = M/2): g2 = 1 + 2/M without the shot term 1/nbar (1.5 against 1.75 at "
     "nbar = 4, M = 4), and weight on odd photon numbers, which squeezed vacuum does not populate (38 % for M = 1, "
     "nbar = 4). Use `multimode_bsv_pn(..., exact=True)`, the M-fold convolution of `squeezed_vacuum_pn` (even n only, "
     "g2 = 1 + 2/M + 1/nbar)"),
    ("`qhhg.quantum_hhg_spectrum` (its default stratified intensity nodes)",
     "the CDF midpoints undersample a heavy intensity law (24 nodes: <I> 2.4 % and <I^2> 14 % low for single-mode BSV, "
     "0.8 and 4.1 % for M = 4), and the ensemble spectrum converges slowly in the node number, the single-intensity "
     "yield oscillating with I: 0.18-0.23 dex rms from an 800-node reference at 24 nodes, 0.06-0.08 at 96 (SFA, "
     "1.5e14 W/cm^2, 800 nm). Compare node counts (`node_spectra=True` returns each node's spectrum), take "
     "`node_scheme=\"gauss\"` for exact intensity moments, or `experiment.run_experiment` with its convergence "
     "certificates"),
    ("the gas densities of `propagation.phasematching` (`delta_k_budget`, `critical_ionization`, "
     "`phase_matching_report`) and of the phase-matching factors built on `GAS_DELTA_N_800`",
     "the refractivity table is n - 1 at 1 bar and 273.15 K (2.652x10^25 m^-3) and scales with the pressure, while the "
     "free electrons and the absorption take RHO_ATM = 2.5x10^25 m^-3 per bar (289.7 K): the neutral term is that of a "
     "gas 6 % denser than the one whose plasma and absorption it is weighed against, so eta_c(Ar, 800 nm) is 3.76 % "
     "where densities at one temperature give 3.55 % (3.50 % from Borzsonyi's Sellmeier formula; Ne 0.93 against "
     "0.87 %, He 0.47 against 0.45 %). The commonly quoted 3.8 % carries the same mixture (N_atm = 2.5x10^25 m^-3 with "
     "n - 1 at one atmosphere, as in Nefedova et al.), and the stored records and the papers' numbers use it. For one "
     "temperature, scale the neutral term by RHO_ATM / 2.652x10^25 = 0.943"),
    ("`expdata.nanotip_bsv_emission.electron_distribution` (its last bin)",
     "the counts are returned up to `n_max` with P(N >= n_max) in the last bin: the distribution of a counter that "
     "saturates at n_max, whose moments are those of min(N, n_max). At the defaults (0.27 electrons, order 4, one-mode "
     "BSV) g2 from it is 125.5 against the 183.9 of the uncut law; ask for n_max of several thousand (4000: 182.9) or "
     "use `imprinted_g2`. About 3.5 s at the defaults"),
    ("`strong_field.nondipole.sfa_photon_momentum_share` (its momentum grid)",
     "the moments converge only once the grid resolves the above-threshold rings, which takes more points as U_p/omega "
     "grows: hydrogen, four cycles at 800 nm, n = 41 gives 0.226 at 1e14 W/cm^2 but 0.157 at 2e14 (0.240 at n = 61, "
     "0.220 at n = 81); at 1600 nm 0.497 at n = 41 and 0.251 at n = 61. The cost grows as n^3 (7 s at n = 41, 61 s "
     "at n = 81). The function computes the share again on round(0.75 n) points and warns when "
     "the two differ by more than `tol` (0.01)"),
    ("`tdse3d.bound_states` on the uniform `RadialGrid`",
     "the three-point Laplacian converges as dr^2 with a large coefficient for a potential deep near the nucleus: "
     "argon's 3p level (Tong-Lin) is -0.6965, -0.6007 and -0.5813 at dr = 0.1, 0.05 and 0.02 against -0.5797 on the "
     "graded FE-DVR grid; hydrogen's 1s is -0.500009 at dr = 0.1. Use `tdse3d.fedvr_bound_states` for many-electron "
     "atoms"),
    ("`quantum_streaking.streaking_trace` at its default photoelectron width",
     "sigma0_sq = 2e-4 with coupling 0.08 is rho = 16, outside the regime the capability registry states (rho <= 10): a "
     "transform-limited photoelectron that narrow lasts at least 1/(2 p0 sigma0) = 428 as, about 1/omega, where the "
     "impulsive model overstates the 2-omega modulation (a wavepacket of that duration keeps B^4 = 0.13 of it). The same "
     "default is in `classical_noise_trace`, `expdata.required_electrons`, `empirical_trace`, `load_streaking_csv`, "
     "`casestudies.streaking_certification_budget` and `applications.streaking_field_sensitivity`, and records "
     "`stammer2026_streaking` and `detector_metrology` use it. Pass sigma0_sq = 0.01 (rho = 0.32, the paper's case "
     "study) or a `wavepacket`; the mechanism views draw at 0.004 and 0.001, inside the regime"),
    # What explain outlines or refuses rather than computes
    ("`viz.explain` of a bicircular driver (`driver/bicircular`)",
     "the observable is outlined, not computed: `run_experiment` refuses a field that rotates in the plane (its media "
     "respond to a linearly polarized field), so the panel draws the orders and helicities the dynamical symmetry "
     "allows (`structured_light.bicircular_allowed_harmonics`; for the omega-2omega field 3k +/- 1 with helicity +/- 1, "
     "multiples of 3 forbidden), not their strengths. For the spectrum drive a two-dimensional medium "
     "(`applications.forbidden_harmonic_spectrum` with `media.SBEMedium` on a two-dimensional lattice, or "
     "`media.vector_response`); the mechanism panel computes the rosette"),
    ("`viz.explain` of a heavy-tail driver (`driver/heavy_tail`)",
     "the observable is refused with the library's reason: a power-law intensity law whose mean and variance diverge has "
     "no ensemble average over intensity nodes. Sample the law (`bsv_source.sample_pareto_photons`) and report medians "
     "and quantiles; the mechanism panel draws the law itself (`intensity_law`)"),
    ("`viz.explain`'s computed observables",
     "every route runs at the scenario's own values (stated or assumed) and the kind's own model and grid, however long it takes: "
     "under 2 s for the SFA (a quantum driver's eight intensity nodes included), the solids, the tips, the free field "
     "and the detectors, about 7 s for the 1D TDSE, about 45 s for a molecule's single-trajectory burst spectra (H2+ "
     "included) and about two minutes for a 3D TDSE atom on one core. The result is cached by the scenario's "
     "fingerprint (32 entries); `observable=\"outline\"` draws the closed forms instead and names the call that "
     "computes the panel"),
    ("`viz.explain` of a stated observable that no route computes (presets theidel2024, lemieux2025, heimerl2025)",
     "the panel names the observable and the route its target kind has instead, and prints the record's closed form "
     "where there is one: theidel2024's cross-correlations and two-mode squeezing between harmonics (one harmonic's "
     "photon statistics are the question `harmonic_statistics` once a detector is stated), lemieux2025's g2 of the high-harmonic sidebands (a first-order sideband inherits "
     "g2 = 1 + 2/M of an M-mode seed; the seed's M is unstated), heimerl2025's post-selected electron spectra "
     "(outlined by the rescattering cut-off 10 Up at the mean local field, derived from the stated intensity at the "
     "apex, and by each shot's cut-off on the BSV intensity law: the median shot's 4.2 eV, 1 in 100 above 62 eV)"),
    ("`qhhg.bsv_solid_hhg.harmonic_yield(driver=\"bsv\")` as a model of a solid's BSV-driven harmonics (presets "
     "rasputnyi2024-LN and -aSi)",
     "the coherent power-law response averaged over the BSV intensity law overstates the measured BSV/coherent "
     "enhancement of lithium niobate at 0.69 TW/cm^2 (Supplementary Fig. S2c) by 4.3, 34, 8.0 and 1.4 times at H4-H7, "
     "and predicts BSV yield slopes of 0.33-0.44 for H4-H6 where the Source Data give 1.2-1.8 "
     "(`docs/data/rasputnyi2024/averaging_test.json`); the shot-resolved BSV yields scale with other exponents than "
     "the coherent ones below 2 TW/cm^2 (3.83, 5.98, 2.89 and 3.16 for H4-H7; a-Si 4.70 and 3.28 for H5 and H7) and "
     "saturate above it. The paper reproduces its data by averaging simulated coherent spectra over the Q function. "
     "`viz.explain` draws the average with these checks (outside its validity)"),
    ("`questions.route_validity`",
     "a route's validity on one answer, not whether a question applies: a route on a driver it does not run on, or a "
     "scenario with unstated values, is \"not applicable\", but the question's requirements and models "
     "are checked only by `questions.ask`. A figure shows a question's validity only from an Answer "
     "(`questions.explain`)"),
]

ORDER = ("cluster",)
TITLES = {
    "cluster": "Needs a requested long run",
}
INTRO = {
    "cluster": "The code exists and its own checks pass; these comparisons need runs on a cluster, specified in "
               "docs/long_runs/requested/specification.md, and are computed again from their results. The capability is "
               "not claimed at these points.",
}
LIMITS_INTRO = ("The records of the validation suite compute these comparisons outside the documented domain of what they "
                "test. They are not checks of the suite: the stored suite holds each with its value and criterion, and "
                "the capability is documented with the limit named here. Do "
                "not use a model beyond it.")


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render(status: dict[str, Any]) -> str:
    counts = status["counts"]
    kinds = status["limit_kinds"]
    lines = ["# Capability status", "",
             "<!-- generated by tools/gen_capabilities.py from ultrafastq.benchmarks.failure_classes and ultrafastq.benchmarks.limits; do not edit -->", "",
             "Every capability of the library is backed by checks of the validation suite (`docs/validation_report.html`). "
             "This page lists the exceptions: the checks that fail until a requested long run returns, the limits of "
             "validity that the suite reports beside its checks, and the inputs the library does not have. A capability is "
             "claimed only where its checks pass; the README and the guides state the limits below.", "",
             "| What | Number |", "|---|---|"]
    for c in ORDER:
        lines.append(f"| Checks that fail: {TITLES[c][0].lower()}{TITLES[c][1:]} | {counts[c]['failures']} |")
    for k, meaning in kinds.items():
        lines.append(f"| Limits of validity: {meaning} | {len(status['limits'][k])} |")
    lines.append(f"| Comparisons that need data their authors hold | {len(status['unavailable'])} |")
    lines += ["", "## Not available", "", "| What | Why |", "|---|---|"]
    lines += [f"| {_cell(a)} | {_cell(b)} |" for a, b in UNAVAILABLE]
    lines += ["", "The comparisons of the records that these routes would decide:", "", "| Comparison | Route | Why |", "|---|---|---|"]
    lines += [f"| `{r['record']}/{r['check']}` | {_cell(r['route'])} | {_cell(r['why'])} |" for r in status["unavailable"]]
    lines += ["", "## Documented limits", "",
              "These models and questions pass their own checks, but not everywhere a user might take them: the limit is "
              "stated in the docstring, and the tutorials do not use them beyond it.", "",
              "| What | Limit, and what to use instead |", "|---|---|"]
    lines += [f"| {_cell(a)} | {_cell(b)} |" for a, b in LIMITS]
    for c in ORDER:
        rows = status["checks"][c]
        if not rows:
            lines += ["", f"## {TITLES[c]}", "",
                      "No check of the suite fails: no comparison waits for a long run (`docs/long_runs.md`)."]
            continue
        lines += ["", f"## {TITLES[c]}", "", INTRO[c], "", "| Check | What it says | Action |", "|---|---|---|"]
        for r in rows:
            tag = " (unconverged)" if r["kind"] == "unconverged" else ""
            lines.append(f"| `{r['record']}/{r['check']}`{tag} | {_cell(r['what'])} | {_cell(r['action'])} |")
    lines += ["", "## Limits of validity", "", LIMITS_INTRO]
    for k, meaning in kinds.items():
        rows = status["limits"][k]
        if not rows:
            continue
        lines += ["", f"### {meaning[0].upper()}{meaning[1:]}", "", "| Comparison | What it finds | Documented as |", "|---|---|---|"]
        lines += [f"| `{r['record']}/{r['check']}` | {_cell(r['what'])} | {_cell(r['documented'])} |" for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from ultrafastq.benchmarks.failure_classes import capability_status
    out = ROOT / "docs" / "capabilities.md"
    out.write_text(render(capability_status()))
    print("wrote", out)


if __name__ == "__main__":
    main()
