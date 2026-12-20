# %% [markdown]
# The last notebook of the chapter takes the evidence machinery from single checks to the decisions built on them:
#
# - **Evidence gates**: a research direction of the library (the quantum state of the harmonics, back-action
#   on the driver, photoelectrons, solids, molecules, collective effects, attosecond metrology) is listed as a capability
#   only when its evidence passes a fixed gate; otherwise it is listed as experimental, with what is missing.
# - **Registered predictions**: a number computed *before* the experiment or the cluster run that will test it,
#   frozen by a hash of its registration block, scored when the result arrives, corrected only by a new entry that
#   supersedes it, and never withdrawn once scored. The misses stay in the record.
# - **Statistical protocols**: the many tests of the suite controlled for multiplicity, the library's uncertainties
#   tested for coverage where the truth is known, and every amendment of a protocol logged with whether the data had
#   been seen.
# - **Reproduction levels**: what it takes to reproduce the papers, from the installation (level 0) to the cluster
#   campaigns (level 3), and which stored results can never be recomputed (measurements, external codes).
#
# **You will learn**
# - to read the gates of the directions and what keeps a direction experimental;
# - to read the project's prediction registry and its calibration, and to register, supersede, withdraw and score a
#   prediction of your own in a private registry;
# - to read the multiplicity control and the coverage checks of the suite;
# - to plan a reproduction at each level, and to trace each claim of the papers to the file it reads.
#
# Nothing heavy is computed here (three closed-form answers and a QuTiP evaluation of the same model): the project
# registry is only read, and the demonstration registry is a temporary directory in the working directory. Library
# modules used: `ultrafastq.benchmarks` (evidence gates, predictions, statistical protocols, limits of validity, claims),
# `ultrafastq.questions`, `ultrafastq.reproduce`.

# %%
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import qutip as qt
import ultrafastq as uq
from ultrafastq.benchmarks import limits
from ultrafastq.benchmarks import statistical_protocols as sp
from ultrafastq.benchmarks.claims import CLAIMS, prediction_ref
from ultrafastq.benchmarks.evidence_gates import evidence_gate_report
from ultrafastq.benchmarks.predictions import (Measurement, PredictionRegistry, prediction_calibration, prediction_status,
                                               project_registry, register_prediction, score_prediction, stated_tolerance,
                                               withdraw_prediction)
from ultrafastq.questions import DIRECTIONS, ask
from ultrafastq.reproduce import LEVELS, STORED_KINDS, claims_map, load_manifest, load_stored_suite, plan
from ultrafastq.scenario import Scenario
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Evidence gates of the research directions
#
# A direction is listed as a capability of the software paper only when it has at least three passing closed-form (CF)
# checks, at least one passing check against an independent code (IC) or reproduced data (RD), at least one registered
# prediction that no later entry supersedes, a certifiable question (certificates on its expensive results), and a
# flagship notebook that runs from a preset. `evidence_gate_report` computes the gates from the stored suite, the
# prediction registry, the question registry and the notebooks; failed checks are listed apart and never count. The
# currency of the stored suite was the subject of notebook 7.14, so it is read here without that check.

# %%
suite = load_stored_suite(check=False)
gates = evidence_gate_report(suite)
print(f"{'':3s} {'CF':>3s} {'IC':>3s} {'RD':>3s} {'pred':>4s}  {'verdict':12s} direction")
for d, g in gates.items():
    print(f"{d:3s} {g['CF']:3d} {g['IC']:3d} {g['RD']:3d} {g['predictions']:4d}  {g['verdict']:12s} {DIRECTIONS[d]}")
    if g["missing"]:
        print(f"{'':8s}missing: {', '.join(g['missing'])}")
    for f in g["failed"]:
        print(f"{'':8s}failed, listed apart: {f}")
print("\nnotebooks the gate found: " + ", ".join(sorted({n for g in gates.values() for n in g["notebooks"]})))

# %% [markdown]
# The evidence behind one registered prediction of the papers, the attosecond timing jitter under single-mode BSV,
# as the `evidence_graph` view draws it from the stored suite: the claim, read from the prediction registry, the
# open entry it quotes and the certificate of the computation that entry registered; below, every node of the stored
# graph, the checks by status and the rest by kind. A direction's gate counts such an entry while no later one
# supersedes it.

# %%
viz.mechanism(name="evidence_graph", claim="claim:c7_jitter_prediction")

# %% [markdown]
# ## 2. The project's prediction registry
#
# Each entry holds the question, the scenario and its fingerprint, the value with its uncertainty budget, the route
# and model, the target experiment and the scoring rule; its id is the first 16 hex digits of the SHA-256 of that
# registration block, so `verify` detects any later edit. Scores are separate files appended next to the entry; the
# scores so far come from the library's own later computations, mostly its long runs (measurements of kind
# `simulation`). A budget of systematic ranges only is scored by whether the difference lies within the ranges, without
# a pull. The calibration counts the latest score of each scored prediction: scores with a one-sigma uncertainty are
# tested for coverage, range-only scores are counted apart. A registry that kept only its successes would be worthless:
# here the misses stay, and each one is a limit of validity of the suite (record `predictions`, kind *prediction*;
# notebook 7.14).

# %%
reg = project_registry()
entries = reg.entries()
superseded = {e["registration"]["supersedes"]["id"] for e in entries if e["registration"].get("supersedes")}
status = Counter(prediction_status(e, superseded) for e in entries)
print(f"{len(entries)} registered predictions: " + ", ".join(f"{n} {s}" for s, n in status.most_common()))
print(f"every registration block matches its id: {all(reg.verify(e) for e in entries)}")
print("measurements of the scores: " + ", ".join(f"{n} {k}" for k, n in
                                                 Counter(e["scores"][-1]["measurement"]["kind"] for e in entries if e["scores"]).items()))
print(f"\n{'id':8s} {'question':28s} {'predicted':>10s} {'measured':>10s} {'pull':>6s}  outcome")
scored = [e for e in entries if e["scores"]]
for e in scored:
    r, s = e["registration"], e["scores"][-1]
    pull = f"{s['pull']:6.2f}" if np.isfinite(s["pull"]) else "     -"
    print(f"{e['id'][:8]} {r['question']:28s} {r['value']:10.4g} {s['measurement']['value']:10.4g} {pull}  {s['outcome']}")
cal = prediction_calibration(reg)["overall"]
print(f"\n{cal['n']} scored: {cal['n_range_only']} against systematic ranges only, {cal['range_only_within']} of them within; "
      f"{cal['n_probabilistic']} with a one-sigma uncertainty, {round(cal['coverage_95'] * cal['n_probabilistic'])} of them "
      f"within 95 %; "
      f"{cal['inconsistent']} inconsistent")
misses = [e for e in scored if e["scores"][-1]["outcome"] == "inconsistent"]
for e in misses:                              # an inconsistent score is a limit of validity of the suite, not a failed check
    kind, what, documented = limits.LIMITS[("predictions", f"{e['registration']['question']}__{e['id']}")]
    print(f"  {e['id'][:8]}: {kind}: {what} ({documented})")

# %% [markdown]
# ## 3. Register, supersede, withdraw and score a prediction of your own
#
# A private registry is a directory; here it is a copy of the project's in the working directory, removed at the end,
# so that the rules can be tried on real entries without touching them. The prediction is a cheap, closed-form answer
# of a registered question: the visibility of a RABBITT sideband dressed by squeezed vacuum (chapter 3 explains the
# physics; [README](../03_attosecond_quantum_optics/README.md)), asked on the gas-phase scenario of the library's own
# predictions. The question has no certifier, so no convergence certificate is required.
#
# A registered entry is never edited. When an input turns out wrong, the correction is a new entry that names the one it
# supersedes and why; claims that quote `live:<question>` follow it without a typed id. An open entry registered by
# mistake is withdrawn with its reason, as a separate record.

# %%
work = Path(tempfile.mkdtemp(prefix="registry_", dir="."))    # in the working directory
shutil.copytree(reg.path, work / "predictions")
mine = PredictionRegistry(work / "predictions")
sc = Scenario.preset("argon-bsv")
target = "a RABBITT run in argon dressed by squeezed vacuum with one photon (tutorial demonstration)"
a1 = ask("rabbitt_dressing_visibility", sc, dressing="squeezed_vacuum", mean_photons=1.0)
e1 = register_prediction("rabbitt_dressing_visibility", sc, answer=a1, target_experiment=target, registry=mine)
print(f"registered {e1['id']}: V = {a1.value:.4f} (route {a1.route}, model {a1.model}, validity {a1.validity.verdict}, "
      f"evidence {a1.evidence['records']})")
a2 = ask("rabbitt_dressing_visibility", sc, dressing="squeezed_vacuum", mean_photons=1.0, pathway_ratio=0.8)
e2 = register_prediction("rabbitt_dressing_visibility", sc, answer=a2, target_experiment=target, registry=mine,
                         supersedes={"id": e1["id"][:8], "reason": "the ratio of the two pathways was measured: 0.8"})
a3 = ask("rabbitt_dressing_visibility", sc, dressing="coherent", mean_photons=1.0)
e3 = register_prediction("rabbitt_dressing_visibility", sc, answer=a3, target_experiment=target, registry=mine)
withdraw_prediction(e3["id"], "registered with the wrong dressing field", registry=mine)
ents = mine.entries()
sup = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
for name, e in (("first", e1), ("correction", e2), ("mistake", e3)):
    print(f"{name:10s} {e['id'][:8]}  V = {e['registration']['value']:.4f}  {prediction_status(mine.get(e['id']), sup)}")
live = prediction_ref("live:rabbitt_dressing_visibility", ents)
print(f"live:rabbitt_dressing_visibility -> {live[:8]}")

# %% [markdown]
# The scenario of these predictions, as `Scenario.draw` draws the preset with its provenance marks. The question
# reads the frequency of its driver (800 nm) and the ionization potential of its atom (argon); the dressing field,
# squeezed vacuum with one photon, is the question's own argument, so the statistics of the BSV driver do not enter
# it.

# %%
sc.draw()

# %% [markdown]
# The corrected prediction's physics, as the `rabbitt_paths` view draws it on the same scenario, with
# squeezed-vacuum dressing of one photon and the measured pathway ratio 0.8: the harmonics of argon and their
# sidebands, and one sideband against delay, whose visibility, 0.9924, is the value registered above.

# %%
viz.mechanism(sc, "rabbitt_paths", dressing="squeezed_vacuum", nbar=1.0, pathway_ratio=0.8)

# %% [markdown]
# A prediction need not come from a registered question. An experimenter's stated value of any named quantity
# registers as well, with a stated tolerance. Such a quantity has no certifier, so no certificate is asked for.

# %%
e4 = register_prediction("sideband_contrast_estimate", sc, value=0.93, quantity="the sideband contrast an experimenter expects",
                         budget=stated_tolerance(0.93, absolute=0.03), target_experiment=target, registry=mine)
r4 = e4["registration"]
print(f"stated value {e4['id'][:8]}: {r4['quantity']} = {r4['value']} +- {r4['budget']['contributions'][0]['low']} "
      f"(question {r4['question']!r}, not a registered one; certificates: {r4['certificates'] or 'none needed'}); "
      f"{prediction_status(mine.get(e4['id']), sup)}")

# %% [markdown]
# Scoring: the same sideband signal computed by QuTiP, an independent code, in a truncated Fock space,
# $S(\tau)=\langle B^\dagger B\rangle$ with $B = e^{i\omega\tau}a + M\,e^{-i\omega\tau}a^\dagger$, and its visibility
# defined as the question defines it: the amplitude of the $2\omega$ oscillation over the mean,
# $V = 2|S_{2\omega}|/S_0$. (The peak-to-valley ratio on a grid of delays that misses the extremum is another
# definition, and differs here by $5\times10^{-6}$; that is what the `definition` of a measurement is for.) The
# uncertainty is numerical, stated as a range: the tolerance of the suite's check of the same comparison
# (`attosecond_trains/rabbitt_dressing_against_qutip`, $10^{-6}$ of the signal). The score is appended, the registration
# block is verified first and never changed, and its evidence class follows from the measurement (IC).

# %%
w = sc.driver.omega_au
a = qt.destroy(80)
rho = qt.ket2dm(qt.squeeze(80, np.arcsinh(1.0)) * qt.basis(80, 0))


def sideband(delays, ratio=0.8):
    """The sideband signal <B^dag B> of the squeezed vacuum (one photon), from QuTiP."""
    out = []
    for t in delays:
        b = np.exp(1j * w * t) * a + ratio * np.exp(-1j * w * t) * a.dag()
        out.append(qt.expect(b.dag() * b, rho).real)
    return np.array(out)


tau = np.linspace(0, 2 * np.pi / w, 64, endpoint=False)
signal = sideband(tau)
v_qutip = 2 * abs(np.mean(signal * np.exp(-2j * w * tau))) / np.mean(signal)
grid = sideband(np.linspace(0, 2 * np.pi / w, 64))
v_peak = (grid.max() - grid.min()) / (grid.max() + grid.min())
m = Measurement(v_qutip, range_low=1e-6, range_high=1e-6, kind="simulation", independent_code=True,
                source="QuTiP, 80 Fock states (this notebook)",
                definition="2|S_2w|/S_0: the 2 omega Fourier amplitude of the sideband signal over its mean, one period")
s2 = score_prediction(e2["id"], m, registry=mine)
print(f"QuTiP V = {v_qutip:.10f}, predicted {e2['registration']['value']:.10f}: difference {s2['difference']:.1e}")
print(f"(peak-to-valley on 64 delays from 0 to one period, both ends included: {v_peak:.10f})")
print(f"outcome: {s2['outcome']} (evidence class {s2['evidence_class']}); status now "
      f"{prediction_status(mine.get(e2['id']), sup)}")

# %% [markdown]
# The rules hold: an edited copy of an entry fails verification, a scored prediction cannot be withdrawn (its outcome
# stands), a withdrawn one is not scored, and the scoring rule fixed at registration cannot be replaced afterwards.

# %%
edited = json.loads((mine.path / f"{e2['id']}.json").read_text())
edited["registration"]["value"] += 0.01
print(f"an edited copy verifies: {mine.verify(edited)}; the entry as registered: {mine.verify(mine.get(e2['id']))}")
attempts = {"withdraw the scored correction": lambda: withdraw_prediction(e2["id"], "the outcome is inconvenient", registry=mine),
            "score the withdrawn mistake": lambda: score_prediction(e3["id"], m, registry=mine),
            "score with k = 3 instead of 2": lambda: score_prediction(e2["id"], m, k=3.0, registry=mine)}
refused = []
for what, attempt in attempts.items():
    try:
        attempt()
    except ValueError as err:
        refused.append(what)
        print(f"{what}: refused ({err})")

# %% [markdown]
# ## 4. Multiplicity, coverage and amendments
#
# The suite holds many statistical tests: the pulls of the reproductions of measured data, the chi-squared criteria of
# their protocols and the scores of predictions with a probabilistic budget. At 5 % each, a family of tests rejects some
# true models by chance. `multiplicity_report` applies Benjamini-Hochberg (false-discovery rate) within each record and
# across the suite, and Holm (family-wise error rate) to the headline family: the goodness-of-fit and out-of-sample
# criteria of the protocols and the scored predictions.

# %%
mr = sp.multiplicity_report(suite)
tests = mr["tests"]
p = np.array([t.p.value for t in tests])
print(f"{mr['n_tests']} tests: " + ", ".join(f"{n} {k}" for k, n in Counter(t.kind for t in tests).items())
      + f"; smallest p {mr['min_p']:.3f}")
print(f"Benjamini-Hochberg across the suite at q = {mr['q']}: {len(mr['suite']['discoveries'])} discoveries "
      f"(smallest adjusted p {mr['min_suite_adjusted']:.3f})")
for rec, v in mr["by_record"].items():
    print(f"  within {rec}: {v['n']} pulls, smallest p {v['min_p']:.3f}, adjusted {v['min_adjusted']:.3f}, "
          f"{len(v['discoveries'])} discoveries")
print(f"Holm on the headline family ({len(mr['headline']['tests'])} tests) at alpha = {mr['alpha']}: "
      f"{len(mr['headline']['rejected'])} rejections (smallest adjusted p {mr['min_headline_adjusted']:.3f})")

# %%
order = np.argsort(p)
rank = np.arange(1, len(p) + 1)
headline = np.array([t.id in mr["headline"]["adjusted"] for t in tests])[order]
fig, ax = plt.subplots()
ax.plot(rank[~headline], p[order][~headline], "o", label="pull of a reproduction")
ax.plot(rank[headline], p[order][headline], "s", label="headline: goodness of fit, out of sample")
ax.plot(rank, mr["q"] * rank / len(p), "k-", lw=1, label=f"Benjamini-Hochberg line, q = {mr['q']}")
ax.set_xlabel("rank of the p-value")
ax.set_ylabel("p-value")
ax.set_yscale("log")
ax.set_ylim(1e-3, 3)
ax.set_xticks(rank[1::2])
ax.set_title("The statistical tests of the stored suite")
ax.legend(loc="lower right")
fig.tight_layout()

# %% [markdown]
# A discovery would be a p-value below the line; none is. Coverage is the other half: where the truth is known, the
# library's intervals must cover it at their nominal rates. The record `statistical_protocols` runs four families of
# synthetic experiments (the scoring rule of predictions, the bootstrap of ensemble spectra, the node certificate of
# driver ensembles, the standard errors of quantum-jump trajectories) and requires each coverage to lie within three
# binomial standard errors of its nominal rate. The amendment log lists every change of a reproduction protocol.

# %%
cov = [r for r in suite["results"] if r.benchmark == "statistical_protocols"]
for r in cov:
    print(f"{r.check}: passed {r.passed} ({r.expected})")
print(f"\nthree binomial standard errors at 95.4 %: {sp.binomial_band(0.954, 20000):.4f} for 20000 trials, "
      f"{sp.binomial_band(0.954, 400):.4f} for 400")
print("\namendments of the reproduction protocols:")
for am in sp.amendment_log():
    print(f"  {am['protocol']} ({am['date']}, data seen: {am['data_seen']}): {am['change']}")

# %% [markdown]
# ## 5. Reproduction levels
#
# `reproduce` describes four levels (`ultrafastq reproduce paper --level N` runs the first three; `--dry-run` lists the
# steps). Each rule of the manifest `reproduce.toml` names its steps, outputs and estimated cost; what no rule can
# recompute is listed by kind, and `claims_map` traces each claim of the papers to the file it reads and the level
# that recomputes it.

# %%
for lv, what in LEVELS.items():
    steps = plan(lv)
    print(f"level {lv}: {what}\n    {len(steps)} steps, e.g. {steps[0]['step']}")
est = [s["estimate_min"] for s in plan(2) if s.get("estimate_min")]
print(f"\nlevel 2: {len(est)} rules with an estimate, {sum(est) / 60:.0f} h in total on a workstation")
print("level 3: " + ", ".join(s["step"].removeprefix("rule ") for s in plan(3)))
man = load_manifest()
kinds = Counter(s["kind"] for s in man["stored"])
print(f"\n{len(man['stored'])} stored results no rule recomputes:")
for k, meaning in STORED_KINDS.items():
    print(f"  {kinds.get(k, 0):3d} {k:12s} {meaning}")
cmap = claims_map()
print(f"\nthe {len(cmap)} claims of the papers and what they read:")
for c in cmap:
    level = f"level {c['level']}" if c["level"] is not None else "stored "
    print(f"{c['claim']:28s} {level}  {c['reads']}")

# %% [markdown]
# ## Checks
#
# Each verdict follows from its gates; the project registry verifies entry by entry and its calibration counts add up;
# every miss is a limit of validity of the kind prediction; in the private registry the correction is live, the first entry superseded, the
# mistake withdrawn, the stated value of an unregistered quantity open without certificates, the score consistent and of
# class IC, and every forbidden step refused; adjusted p-values never fall below the raw ones and none is a discovery;
# the coverage checks pass; and every claim is traced.

# %%
for g in gates.values():
    assert (g["verdict"] == "capability") == all(g["gates"].values())
    assert g["missing"] == [k for k, ok in g["gates"].items() if not ok]
assert all(reg.verify(e) for e in entries) and sum(status.values()) == len(entries)
assert cal["n"] == len(scored) == cal["n_range_only"] + cal["n_probabilistic"]
assert all(limits.status("predictions", f"{e['registration']['question']}__{e['id']}", passed=False) == "limit"
           and limits.LIMITS[("predictions", f"{e['registration']['question']}__{e['id']}")][0] == "prediction" for e in misses)
assert prediction_status(mine.get(e1["id"]), sup) == "superseded" and live == e2["id"]
assert prediction_status(mine.get(e3["id"]), sup) == "withdrawn"
assert r4["question"] == "sideband_contrast_estimate" and not r4["certificates"] and prediction_status(mine.get(e4["id"]), sup) == "open"
assert s2["outcome"].startswith("consistent") and s2["evidence_class"] == "IC" and abs(s2["difference"]) < 1e-9
assert abs(v_peak - v_qutip) > 1e-6
assert not mine.verify(edited) and refused == list(attempts)
assert len(project_registry().entries()) == len(entries)
assert all(mr["suite"]["adjusted"][t.id] >= t.p.value - 1e-12 for t in tests)
assert all(mr["headline"]["adjusted"][i] >= next(t.p.value for t in tests if t.id == i) - 1e-12 for i in mr["headline"]["tests"])
assert not mr["suite"]["discoveries"] and not mr["headline"]["rejected"]
assert len(cov) == 4 and all(r.passed for r in cov)
assert sorted(LEVELS) == [0, 1, 2, 3] and all(s["cluster"] for s in plan(3))
assert {c["claim"] for c in cmap} == {c.id for c in CLAIMS}
shutil.rmtree(work)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `benchmarks.evidence_gates.evidence_gate_report` decides which research directions are capabilities, from passing
#   checks by evidence class, registered predictions, certifiable questions and notebooks.
# - `benchmarks.predictions`: registration of an answer or of a stated value, frozen by a hash; scores appended,
#   corrections by superseding entries, withdrawals with reasons, refusals for everything else; `prediction_calibration`
#   counts the hits and the misses.
# - `benchmarks.statistical_protocols`: multiplicity control (Benjamini-Hochberg, Holm), coverage families, the
#   amendment log.
# - `reproduce`: the levels, the plans, the stored kinds and the claims map.
# - This closes the chapter. The quantum-optical measurements it builds on are in
#   [chapter 0](../00_fundamentals/README.md); the attosecond and KRAKEN tomography in
#   [chapter 3](../03_attosecond_quantum_optics/README.md); the click statistics of harmonics in
#   [chapter 2](../02_quantum_hhg/README.md).
