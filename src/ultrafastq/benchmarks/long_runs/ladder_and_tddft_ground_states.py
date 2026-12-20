# SPDX-License-Identifier: MIT
"""The comparisons of the long runs returned on 2026-12-13 (ultrafastq 3.2.0): the TD-CASSCF ladder of helium with the
step that keeps the eigenmodes it resolves, and the ground states of neon and argon with Octopus 15.1 and SALMON 2.2.2
at four grid spacings.

They read the packaged analysis ``benchmarks/data/long_runs/2026-12-13_ladder_and_tddft_ground_states.json``, which
``docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/analysis.py`` computes from the returned values and from the
radial solution of the two pseudo-atoms (``local.py`` there); the specification is
``docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/specification.md``.  The runs repeat the two comparisons of
the convergence-partner runs that rested on a run that was not sound.  A comparison that meets its criterion is a check
of the suite; one that does not is a limit of validity (``benchmarks.limits``): the ladder from CAS(2,5) to CAS(2,9),
which moves the harmonics by 2 dB, and the two TDDFT codes' ground states, which differ because SALMON 2.2.2 takes the
local potential of a psp8 pseudopotential as zero beyond the file's table.  The comparisons go to the topic records
``tdcasscf_ladder`` and ``tddft_lines``."""
from __future__ import annotations

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]

NAME = "2026-12-13_ladder_and_tddft_ground_states"
RUNS = "the library's own runs (ultrafastq 3.2.0, the ladder and ground-state runs)"
_STATED = "stated before the runs: "
_AFTER = "stated after the runs: "


def checks() -> list:
    out = []
    d = analysis(NAME)
    if not d:
        return out

    def add(record, name, passed, value, criterion, detail):
        out.append(ValidationResult(record, name, bool(passed), float(value), criterion, detail=detail))

    # ---------------------------------------------------------------------------------------- the TD-CASSCF ladder
    k = d["f2_11"]
    r, p = k["runs"], k["pairs"]
    hours = d["runs"]["ladder_hours"]
    add("tdcasscf_ladder", "runs_accepted_with_the_step_on_the_resolved_modes", k["accepted"], k["largest_defect"],
        "helium in the pulse of the channel comparison, CAS(2,5) and CAS(2,9) at dt = 0.05 and 0.025 a.u. with the step that "
        "keeps the eigenmodes it resolves (theta_max 3): every run completes without a step that leaves the orbitals' "
        "orthonormality by more than 1e-3 (the bound at which TDCASSCF.propagate stops a run), its norm at most 1 + 1e-12",
        "the largest defect of a step " + ", ".join(f"{r[n]['largest_defect']:.1e} ({_label(r[n])})" for n in sorted(r))
        + f"; the largest norm 1 {k['largest_norm_minus_1']:+.1e}; no run was stopped. CAS(2,9)'s weakest natural orbital holds "
          f"{r[p['9']['finer']]['weakest_occupation']:.1e} of an electron (CAS(2,5): {r[p['5']['finer']]['weakest_occupation']:.1e}), "
          f"and the step the solver estimates for it is {r[p['9']['finer']]['step_estimate']:.3f} a.u. "
          f"(CAS(2,5): {r[p['5']['finer']]['step_estimate']:.2f} a.u.); the four runs took "
        + ", ".join(f"{hours[n]:.0f}" for n in sorted(hours)[:-1]) + f" and {hours[sorted(hours)[-1]]:.0f} hours on one core")
    add("tdcasscf_ladder", "active_spaces_converged_in_the_step", k["step_converged"], k["largest_step_dev"],
        "the dipole of each active space within 1e-3 (the largest difference over the largest value) between dt = 0.05 and "
        "0.025 a.u.",
        f"CAS(2,5) {p['5']['dipole_rel_dev']:.1e}, CAS(2,9) {p['9']['dipole_rel_dev']:.1e}; the harmonics H3-H13 move by "
        f"{p['5']['lines_rms_db']:.3f} and {p['9']['lines_rms_db']:.2f} dB rms between the steps")
    by = ", ".join(f"H{q} {v:+.2f}" for q, v in zip(k["orders"], k["ladder_db"]))
    add("tdcasscf_ladder", "cas_2_5_against_cas_2_9_within_1db", k["ladder_converged"], k["ladder_rms_db"],
        "CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13 (|A(q w)|^2 of the dipole, Hann window), at the finer step of each, "
        "with both runs accepted and converged in the step",
        f"{k['ladder_rms_db']:.2f} dB rms ({by} dB); H{k['largest_order']} carries it: {k['ladder_rms_db_without_the_largest']:.2f} dB "
        f"rms over the other five orders. H{k['weakest_order']} is the weakest of the six lines in both runs "
        f"({k['weakest_order_below_the_strongest_db']['5']:.0f} and {k['weakest_order_below_the_strongest_db']['9']:.0f} dB below the "
        f"strongest), and the step moves it by {abs(k['step_moves_the_largest_order_db']['9']):.2f} dB in CAS(2,9), so the difference "
        f"is the active space's; at the coarser step the two differ by {k['ladder_rms_db_at_the_coarser_step']:.2f} dB. The ground "
        f"states lie {1e3 * r[p['5']['finer']]['energy_above_exact']:.2f} and {1e3 * r[p['9']['finer']]['energy_above_exact']:.2f} "
        f"millihartree above the exact energy, and the ionization yield of CAS(2,9) is {100 * (k['yield_ratio_9_over_5'] - 1):.0f} % "
        "above CAS(2,5)'s: the harmonic spectrum of the ladder is not converged to 1 dB at CAS(2,9)")
    # -------------------------------------------------------------------------- the ground states of neon and argon
    t = d["f5_2"]
    at = t["atoms"]
    spacings = ("0.3", "0.25", "0.2", "0.15")

    def _oct(a):
        o = at[a]["octopus"]
        return (f"{a}: s " + ", ".join(f"{o[h]['s']:.6f}" for h in spacings) + " and p " + ", ".join(f"{o[h]['p']:.6f}" for h in spacings)
                + f" hartree against {at[a]['reference']['s']:.6f} and {at[a]['reference']['p']:.6f}")
    add("tddft_lines", "octopus_ground_states_at_the_pseudopotentials_levels", t["octopus_accepted"] and t["octopus_at_the_reference"],
        t["octopus_against_the_reference_largest"],
        "Octopus's ground states of neon and argon from the runner's inputs (the local-density approximation, the PseudoDojo "
        "pseudopotentials, a sphere of 20 bohr) are accepted at the four spacings (the self-consistency converged, the outer p "
        "shell degenerate within 1e-4 hartree), and their outer s and p levels lie within 5e-4 hartree of the all-electron levels "
        "the pseudopotentials were fitted to at spacings of 0.2 and 0.15 bohr",
        "at 0.3, 0.25, 0.2 and 0.15 bohr, " + "; ".join(_oct(a) for a in ("Ne", "Ar"))
        + ". The levels still move by " + " and ".join(f"{abs(at[a]['octopus_change_0p2_to_0p15']['s']):.1e} ({a}, s)" for a in ("Ne", "Ar"))
        + " hartree from 0.2 to 0.15 bohr; the pseudopotentials were generated with the correlation of Perdew and Wang and the "
          "codes ran Perdew and Zunger's, which moves the levels of the radial pseudo-atom by "
        + " and ".join(f"{abs(at[a]['radial']['perdew_wang']['s'] - at[a]['radial']['coulomb_tail']['s']):.1e} ({a}, s)" for a in ("Ne", "Ar"))
        + " hartree")

    def _both(a):
        o, s, extra = at[a]["octopus"], at[a]["salmon"], at[a]["p_difference"]
        last = next(x for x in at[a]["salmon_attempts_without_a_result"] if "p" in x)
        return (f"{a}: " + ", ".join(f"{extra[h]:.4f}" for h in spacings) + " hartree (SALMON's p level "
                + ", ".join(f"{s[h]['p']:.4f}" for h in spacings if h in s) + f" and {last['p']:.4f}; Octopus's "
                + ", ".join(f"{o[h]['p']:.4f}" for h in spacings) + ")")
    cut = "; ".join(f"{a}: {1e3 * at[a]['radial']['shift_of_the_cut']['p']:.1f} millihartree for the p level, "
                    f"{at[a]['radial']['electrons_beyond_the_table']:.1e} electrons beyond the table" for a in ("Ne", "Ar"))
    ar = at["Ar"]["salmon"]
    add("tddft_lines", "octopus_and_salmon_p_levels_within_5_millihartree", t["codes_agree"], t["p_difference_largest"],
        "the outer p levels of Octopus and SALMON within 5e-3 hartree at spacings of 0.2 and 0.15 bohr, for neon and for argon: "
        "the two codes' kicks are compared only then (benchmarks.independent.runners.compare_kicks), and are not run for an atom "
        "whose levels differ at both spacings",
        "at 0.3, 0.25, 0.2 and 0.15 bohr the p levels differ by " + "; ".join(_both(a) for a in ("Ne", "Ar"))
        + ": the difference does not change with the spacing, and the kicks were not run. SALMON 2.2.2 evaluates the local "
          "potential of a psp8 pseudopotential from the file's table and takes it as zero beyond the table's last radius "
        + f"({at['Ne']['radial']['table_ends_at']:.2f} bohr in these files) when the system is isolated, where the potential is "
          "-Z_ion/r; the radial pseudo-atom with the potential cut there lies above the one with the Coulomb tail by "
        + cut + " (the comparison radial_pseudo_atom_accounts_for_both_codes). SALMON's runs at 0.15 bohr gave no result: its "
          f"restart writer stops for a box with an odd number of points per edge ({at['Ne']['salmon_attempts_without_a_result'][0]['grid_points']}), "
          "after the eigenvalues quoted here were written, and their self-consistency had not converged in 300 iterations. "
          "SALMON's argon also has its p shell split into one level and two, by "
        + ", ".join(f"{1e3 * ar[h]['p_splitting']:.1f}" for h in spacings if h in ar)
        + " millihartree at 0.3, 0.25 and 0.2 bohr (as the square of the spacing), which the cut does not explain. The runner now "
          "gives SALMON the table continued with the Coulomb tail, an even number of points and 1,000 iterations "
          "(runners.extend_psp8, runners.salmon_box)")

    def _radial(a):
        x = at[a]
        s_ = x["salmon"]
        conv = [h for h in spacings if h in x["salmon_against_the_radial_cut"]]
        return (f"{a}: cut at the table's end s {x['radial']['cut_at_the_table']['s']:.6f} and p {x['radial']['cut_at_the_table']['p']:.6f} "
                "hartree, SALMON " + ", ".join(f"{s_[h]['s']:.6f} and {s_[h]['p']:.6f} ({h} bohr)" for h in conv)
                + f"; with the Coulomb tail s {x['radial']['coulomb_tail']['s']:.6f} and p {x['radial']['coulomb_tail']['p']:.6f}, Octopus "
                + f"{x['octopus']['0.15']['s']:.6f} and {x['octopus']['0.15']['p']:.6f} (0.15 bohr)")
    add("tddft_lines", "radial_pseudo_atom_accounts_for_both_codes", t["radial_accounts_for_both"], t["radial_largest_deviation"],
        "the closed-shell pseudo-atom on a radial grid (the same pseudopotential files and functional): with the local potential "
        "zero beyond the table's last radius its outer s and p levels lie within 2e-3 hartree of SALMON's at every spacing whose "
        "self-consistency converged, and with the potential continued as -Z_ion/r within 5e-4 hartree of Octopus's at 0.2 and "
        "0.15 bohr",
        "; ".join(_radial(a) for a in ("Ne", "Ar"))
        + f". SALMON's log gives the table's last row as {t['salmon_last_row_of_the_table'][0]} and the column of the local potential "
          f"as {t['salmon_local_column'][0]}, outside the columns its continuation beyond the table fills. With the functional the "
          "pseudopotentials were generated with, the radial solution reproduces their all-electron levels within "
        + " and ".join(f"{max(abs(v) for v in at[a]['reference']['radial_perdew_wang_minus_reference'].values()):.0e} hartree ({a})"
                       for a in ("Ne", "Ar")))
    return out


def _label(run):
    return f"CAS(2,{run['orbitals']}) at {run['dt']:g}"


def _m(kind, source):
    return dict(kind=kind, parameter_source=source)


META = {
    ("tdcasscf_ladder", "runs_accepted_with_the_step_on_the_resolved_modes"): _m("signature", _STATED + "1e-3 (the bound of TDCASSCF.propagate) and 1 + 1e-12 (" + RUNS + ")"),
    ("tdcasscf_ladder", "active_spaces_converged_in_the_step"): _m("signature", _STATED + "1e-3 (" + RUNS + ")"),
    ("tdcasscf_ladder", "cas_2_5_against_cas_2_9_within_1db"): _m("signature", _STATED + "1 dB (" + RUNS + ")"),
    ("tddft_lines", "octopus_ground_states_at_the_pseudopotentials_levels"): _m("reference", "external reference: the all-electron levels of the ONCVPSP records of the PseudoDojo table ONCVPSP-LDA-PDv0.4 (van Setten et al., Comput. Phys. Commun. 226, 39 (2018)); Octopus 15.1, run on the cluster; the acceptance of a ground state (1e-4 hartree) " + _STATED.rstrip(": ") + ", the tolerance 5e-4 hartree " + _AFTER.rstrip(": ")),
    ("tddft_lines", "octopus_and_salmon_p_levels_within_5_millihartree"): _m("reference", "external references: Octopus 15.1 and SALMON 2.2.2, run on the cluster; " + _STATED + "5e-3 hartree at 0.2 and 0.15 bohr"),
    ("tddft_lines", "radial_pseudo_atom_accounts_for_both_codes"): _m("reference", "external references: Octopus 15.1 and SALMON 2.2.2, run on the cluster, against the radial solution of the same pseudo-atoms (docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/local.py); " + _AFTER + "2e-3 and 5e-4 hartree"),
}
