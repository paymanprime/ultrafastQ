# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-15 (ultrafastq 2.16.0): argon's harmonic statistics in 3D at 400
output samples per cycle, the plateau to 0.8 I_sat, tilted H2+ in full pulses, even harmonics.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-15_bunching_400_samples.json``, which
``docs/long_runs/2026-10-15_bunching_400_samples/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-15_bunching_400_samples/specification.md``. The checks go to the topic records
``photoelectron_plateau_3d``, ``quantum_driver_bunching``, ``two_centre_minimum_3d``, ``two_colour_even_harmonics``."""
from __future__ import annotations

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]


def checks() -> list:
    """The 400-sample bunching runs with the measures and tolerances stated before the runs
    (docs/long_runs/2026-10-15_bunching_400_samples/specification.md):
    docs/long_runs/2026-10-15_bunching_400_samples/analysis.py,
    docs/long_runs/2026-10-15_bunching_400_samples/data/derived.json (the packaged copy
    benchmarks/data/long_runs/2026-10-15_bunching_400_samples.json)."""
    out = []
    d = analysis("2026-10-15_bunching_400_samples")

    def fmt(seq, f):
        return ", ".join(f(x) for x in seq)

    r1 = d["r10_1"]
    orders = r1["orders"]
    for model, label, diff, ok in (("tdse1d", "1D TDSE", r1["log10_1d_minus_3d"], r1["tdse1d_within"]),
                                   ("sfa", "SFA with depletion", r1["log10_sfa_minus_3d"], r1["sfa_within"])):
        out.append(ValidationResult("quantum_driver_bunching", f"{model}_g2_within_0p62_of_3d_at_400_samples", bool(ok), float(max(abs(x) for x in diff)),
                                    f"|log10 g2 - log10 g2(3D)| <= {r1['tolerance']:.2f} at H3-H25 (stated before the runs)",
                                    detail=f"argon under single-mode BSV at {r1['mean_intensity']:.4e} W/cm^2, the photoelectron and bunching runs' {r1['n_samples']} driver samples, 3D "
                                           f"output at {fmt(r1['pts_per_cycle_3d'], str)} samples per cycle: {label} against 3D, log10 ratio "
                                           + fmt(zip(orders, diff), lambda od: "H%d %+.2f" % od)))
    out.append(ValidationResult("quantum_driver_bunching", "no_squeezing_in_any_model_at_400_samples", bool(r1["no_squeezing"]), 1.0 if r1["no_squeezing"] else 0.0,
                                "lambda_min(K) > 0 at every order in 3D, 1D and SFA", detail="a single atom's harmonics under BSV carry excess noise"))
    out.append(ValidationResult("quantum_driver_bunching", "depletion_clamps_the_3d_bunching_at_400_samples", bool(r1["high_orders_3d_g2_max"] < r1["undepleted_sfa_g2_min"]),
                                float(r1["high_orders_3d_g2_max"]), f"the largest 3D g2 at H9-H25 below the undepleted SFA's {r1['undepleted_sfa_g2_min']:.1f}",
                                detail=f"3D g2 at H9-H25 up to {r1['high_orders_3d_g2_max']:.2f} (H{r1['high_orders_3d_g2_argmax']}); H3-H7 "
                                       + fmt(r1["g2"]["tdse3d"][:3], lambda g: "%.1f" % g)))
    out.append(ValidationResult("quantum_driver_bunching", "g2_at_120_samples_inside_the_400_sample_interval", bool(r1["photoelectron_runs_inside_interval"]),
                                float(max(abs(v) for v in r1["round8_minus_round10_log10_g2"])), "the photoelectron and bunching runs' 120-sample 3D g2 inside the 16-84 % interval at every order",
                                detail="log10 the photoelectron and bunching runs - the 400-sample bunching runs: " + fmt(zip(orders, r1["round8_minus_round10_log10_g2"]), lambda od: "H%d %+.3f" % od)))

    r2 = d["r10_2"]
    best = r2["best"]
    worst = max((v["deviation_from_law"] for v in best.values()), key=abs)
    out.append(ValidationResult("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_law_to_0p8_isat", bool(not r2["outside_6pct_at"]), float(worst),
                                "within 6 % of 10.007 Up + 0.538 Ip at every intensity (stated before the runs)",
                                detail="argon in 3D, the break point along the polarization: "
                                       + fmt(best.items(), lambda kv: "%s I_sat %.2f Up (%+.1f %%; %s%s)" % (
                                           kv[0], kv[1]["plateau_end_Up"], 100 * kv[1]["deviation_from_law"], kv[1]["how"],
                                           "" if kv[1]["sfa_yukawa_depl_end_Up"] is None else "; SFA with depletion %.2f Up" % kv[1]["sfa_yukawa_depl_end_Up"]))))
    out.append(ValidationResult("photoelectron_plateau_3d", "yields_at_most_one_to_0p8_isat", bool(r2["merge"]["check_yields_at_most_one"]),
                                float(max(v["yield"] for v in r2["runs"].values())), "<= 1",
                                detail=fmt(r2["runs"].items(), lambda kv: "%s %.4f" % (kv[0], kv[1]["yield"]))))
    conv = r2["convergence"]
    out.append(ValidationResult("photoelectron_plateau_3d", "end_against_l_max_and_the_surface_to_0p8_isat", bool(all(abs(c["end_change"]) <= 0.03 and abs(c["height_change"]) <= 0.2 for c in conv.values())),
                                float(max(abs(c["end_change"]) for c in conv.values())), "end within 3 %, plateau height within 20 % (stated before the runs)",
                                detail=fmt(conv.items(), lambda kv: "%s end %+.1f %%, height %+.0f %%" % (kv[0], 100 * kv[1]["end_change"], 100 * kv[1]["height_change"]))))

    r3 = d["r10_3b"]
    s = r3["shots"]
    out.append(ValidationResult("photoelectron_plateau_3d", "single_shot_growth_within_the_model_term", False, float("nan"),
                                "the growth of the end from 0.35 to 2.8 I_sat within 6 % of the orbit model's",
                                detail="ends " + fmt(s.items(), lambda kv: "%s %s" % (kv[0], "%.2f a.u." % kv[1]["end"] if kv[1]["end"] is not None else "undetermined (drop %.2f decades)" % kv[1]["largest_drop_decades"]))
                                       + f"; {r3['note']}; growth 0.35 to 1.4 I_sat {r3['growth_0p35_to_1p4']:.2f} against the orbit model's "
                                         f"{r3['growth_orbit_0p35_to_1p4']:.2f} and the SFA's {r3['growth_sfa_0p35_to_1p4']:.2f}"))
    e = [s[k]["end"] for k in ("f0.35_base_R20", "f0.7_base_R20", "f1.4_base_R20")]
    out.append(ValidationResult("photoelectron_plateau_3d", "single_shot_ends_rise_with_the_intensity", bool(all(b > a for a, b in zip(e, e[1:]))), float(e[-1] / e[0]),
                                "rising over 0.35, 0.7 and 1.4 I_sat", detail=fmt(e, lambda v: "%.3f a.u." % v)))

    r5 = d["r10_5"]
    rows = [r for r in r5["rows"] if r["run"].endswith("_l50_m10")]
    worst5 = max((r["off_low"] for r in rows if r["off_low"] is not None), key=abs)
    out.append(ValidationResult("two_centre_minimum_3d", "minimum_follows_the_two_centre_bracket", bool(not r5["misses_low_end"]), float(worst5),
                                "within two orders of k R cos(theta) = pi with the kinetic momentum, inside the plateau (stated before the runs)",
                                detail="tilted H2+ in 8-cycle pulses at 780 nm: " + fmt(rows, lambda r: "%g deg H%d against %.1f" % (
                                    r["angle_deg"], r["minimum_order"], r["bracket_low_order"]))
                                       + "; with Ip added the bracket's upper end lies at "
                                       + fmt(rows, lambda r: "%.1f" % r["bracket_high_order"]) + ", and every minimum lies inside the bracket "
                                         "once its lower end is widened by the two orders of the check; the search ends at 0.95 of the cutoff order (H%.1f), "
                                         "below the upper end at every angle, so the runs do not test that end" % (0.95 * min(r["cutoff_order"] for r in rows))))
    out.append(ValidationResult("two_centre_minimum_3d", "minimum_converged", bool(r5["converged"]), float(max(abs(v) for v in r5["convergence"].values())),
                                "m_max 14 and l_max 60 move the minimum by at most two orders",
                                detail=fmt(r5["convergence"].items(), lambda kv: "%s %+d" % (kv[0], kv[1]))))

    r6 = d["r10_6"]
    out.append(ValidationResult("two_colour_even_harmonics", "measurement_linear_windowed_and_converged", bool(all(r6["checks"].values())), float(r6["relative_uncertainty"]),
                                "linear in eps^2 within 10 %, 40 against 20 cycles within 20 %, dt / 2 and l_max 60 within 20 %",
                                detail=f"H30/eps^2 {fmt(r6['H30_per_eps2']['c20_base'].items(), lambda kv: '%s %.4g' % kv)} (20 cycles); window "
                                       f"{100 * r6['window_change']:+.1f} %; numerics " + fmt(r6["numerics_change"].items(), lambda kv: "%s %+.1f %%" % (kv[0], 100 * kv[1]))))
    out.append(ValidationResult("two_colour_even_harmonics", "prediction_877f0f4a_within_its_budget", bool(r6["passes"]), float(r6["pull"]),
                                f"|pull| <= 2 ({r6['rule']}, registered before the runs)",
                                detail=f"measured {r6['measurement']:.4g} +- {100 * r6['relative_uncertainty']:.1f} % against the registered {r6['registered']:.4g} "
                                       f"(budget {r6['budget_high']:.3g}): {r6['ratio']:.2f} times the prediction, pull {r6['pull']:.2f}; the photoelectron and bunching runs' post-hoc "
                                       "value was about 1e-2"))
    return out


#: the metadata of the checks
META = {
    ("quantum_driver_bunching", "tdse1d_g2_within_0p62_of_3d_at_400_samples"): dict(kind="signature", parameter_source="stated before the runs: 0.62, the local SFA-1D spread (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("quantum_driver_bunching", "sfa_g2_within_0p62_of_3d_at_400_samples"): dict(kind="signature", parameter_source="stated before the runs: 0.62, the local SFA-1D spread (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("quantum_driver_bunching", "no_squeezing_in_any_model_at_400_samples"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs)"),
    ("quantum_driver_bunching", "depletion_clamps_the_3d_bunching_at_400_samples"): dict(kind="signature", parameter_source="chosen: the undepleted SFA's smallest g2 (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("quantum_driver_bunching", "g2_at_120_samples_inside_the_400_sample_interval"): dict(kind="reproduction", parameter_source="the library's own runs: the photoelectron and bunching runs (120 samples per cycle) and the 400-sample bunching runs (the headroom)"),
    ("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_law_to_0p8_isat"): dict(kind="reference", parameter_source="closed form: 10.007 Up + 0.538 Ip (Busuladzic et al. 2006), 6 % stated before the runs (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("photoelectron_plateau_3d", "yields_at_most_one_to_0p8_isat"): dict(kind="analytic", parameter_source="probability conservation (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("photoelectron_plateau_3d", "end_against_l_max_and_the_surface_to_0p8_isat"): dict(kind="signature", parameter_source="stated before the runs: 3 % in the end, 20 % in the height (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("photoelectron_plateau_3d", "single_shot_growth_within_the_model_term"): dict(kind="signature", parameter_source="stated before the runs: 6 %, the model term of the photoelectron predictions' budget (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("photoelectron_plateau_3d", "single_shot_ends_rise_with_the_intensity"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs)"),
    ("two_centre_minimum_3d", "minimum_follows_the_two_centre_bracket"): dict(kind="reference", parameter_source="closed form: k R cos(theta) = pi with the kinetic momentum, two orders stated before the runs (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("two_centre_minimum_3d", "minimum_converged"): dict(kind="signature", parameter_source="stated before the runs: two orders (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("two_colour_even_harmonics", "measurement_linear_windowed_and_converged"): dict(kind="signature", parameter_source="stated before the runs: 10 %, 20 % and 20 % (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
    ("two_colour_even_harmonics", "prediction_877f0f4a_within_its_budget"): dict(kind="signature", parameter_source="registered before the runs: prediction 877f0f4a, pull rule k = 2 (the library's own runs (ultrafastq 2.16.0, the 400-sample bunching runs))"),
}
