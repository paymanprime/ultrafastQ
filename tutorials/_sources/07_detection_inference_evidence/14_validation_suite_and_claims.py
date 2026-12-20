# %% [markdown]
# Everything this chapter taught about evidence, the library applies to itself. Each capability is backed by
# **records** in `ultrafastq.benchmarks`: a published experiment or simulation, or a library record of closed forms and
# independent codes, each with a validator that runs the library's public functions and returns **checks**. The checks
# of all records form the **validation suite**, which is computed and stored with every release
# (`paper/data/validation_suite.json`), so that any user can read it, recompute part of it, and see which numbers of the
# papers rest on which checks. Failures are not hidden: every failing or unconverged check is recorded with its
# **class** and the action the library takes, and `docs/capabilities.md` is generated from them.
#
# **You will learn**
# - to load the stored suite, ask whether it is current for the installed code, and read its counts and its cost;
# - what a record holds (the paper, its quantities with their confidence) and what a check holds (kind, evidence class,
#   computed and measured values, pull);
# - to recompute a record and compare it with the stored one, check by check;
# - how the **claims** of the papers are read from their sources and judged, and how failures are classified.
#
# The whole suite is never recomputed in a tutorial: section 1 shows what it costs, and the command line runs it
# record by record (`ultrafastq suite run`, with the tiers below). Library modules used: `ultrafastq.reproduce`,
# `ultrafastq.benchmarks` (validation, datasets, runner, dashboard, claims, failure classes), `ultrafastq.viz`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import ultrafastq as uq
from ultrafastq.benchmarks import (EVIDENCE_CLASSES, KINDS, evidence_class, evidence_counts, get_benchmark,
                                   residual_dashboard, run_validation_suite)
from ultrafastq.benchmarks import failure_classes, limits
from ultrafastq.benchmarks.certificate_policy import suite_status
from ultrafastq.benchmarks.claims import CLAIMS, Claim, claim_verdict, claims_report
from ultrafastq.benchmarks.runner import HEAVY_SECONDS, QUICK_SECONDS, tiers
from ultrafastq.reproduce import compare_suites, load_stored_suite
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The stored suite of the release
#
# `load_stored_suite` reads the suite and, with its default `check=True`, asks whether it is still current for the
# installed code: a stored record for every validator and none besides (a validator added or renamed since the suite
# was stored shows up as *missing* or *extra*), and each record current in what it depends on, the code, the data files
# and the registry entries hashing as they did when it was computed (definitions hash by their syntax trees, so
# comments and docstrings do not count). A **stale** record is not wrong, but it is unverified for this checkout until
# it is computed again; the reason names what changed. Records computed with other package versions are listed apart.
# A release stores a suite computed with its own code. Between releases, while fixes are made, a checkout is rarely
# current. The output below says whether any record is stale for the installed code, and why.
#
# A check has one of four statuses (`certificate_policy.suite_status`). It **passes** or **fails** by its criterion. A
# check that reports an expensive result must carry a convergence certificate that meets the policy; without one it is
# **unconverged**, counted apart from the passes although its criterion is met. A check whose independent code is not
# installed is **skipped**. Beside its checks the suite reports **limits of validity**, comparisons outside the
# documented domain of the model they test (§6); they are not checks and are counted apart. The papers quote these
# counts.

# %%
suite = load_stored_suite()
st = suite["stored"]
n_failed = suite["n_total"] - suite["n_passed"]
status = suite_status(suite)
print(f"{st['records']} records, {suite['n_total']} checks: {status['passed']} pass, {status['failed']} fail "
      f"({len(suite['known_failures'])} of them registered known failures), {status['unconverged']} are unconverged "
      f"and {status['skipped']} skipped; {suite['n_limits']} limits of validity are reported beside the checks")
for name, why in list(status["unconverged_checks"].items())[:2]:
    print(f"  unconverged: {name}: {why}")
print(f"computed with ultrafastq {', '.join(st['versions'])}; validators without a record: {st['missing'] or 'none'}; "
      f"records without a validator: {st['extra'] or 'none'}")
if st["current"]:
    print("every record is current for this checkout")
else:
    print(f"{len(st['stale'])} records are stale for this checkout; the first three:")
    for rec, why in list(st["stale"].items())[:3]:
        print(f"  {rec}: " + "; ".join(f"{kind} {name} {how}" for kind, name, how in why[:2]))
env = st["environment_differs"]
pkgs = sorted({d[0] for diffs in env.values() for d in diffs})
print(f"{len(env)} records were computed with other versions of {', '.join(pkgs) or 'no package'}")

# %% [markdown]
# The stored suite as an evidence graph, as the `evidence_graph` view draws it for the papers' first claim, the
# $g^{(2)}$ of H19 of argon under single-mode BSV: the claim with its value and verdict, the certificate it is read
# from, and the checks of its record grouped by status, with the record they test against. Below, every node of the
# stored graph, the checks by status and the rest by kind. The badge says whether the stored suite is of the
# installed release.

# %%
viz.mechanism(name="evidence_graph", claim="claim:c1_g2_h19")

# %% [markdown]
# Each stored record keeps its run time on one core, from which the runner forms the **tiers**: *quick* (at most
# 2 s and only closed forms, arithmetic or illustrative models: every commit), *full* (all but the heavy ones:
# nightly, including validators that have no stored record yet) and *heavy* (above 300 s: at release).

# %%
seconds = {k: e["seconds"] for k, e in suite["entries"].items()}
tier = tiers()
print(f"the whole suite: {sum(seconds.values()) / 60:.0f} min on one core")
for name in ("quick", "full", "heavy"):
    keys = tier[name]
    new = sum(k not in seconds for k in keys)
    print(f"  {name:5s} {len(keys):3d} records, {sum(seconds.get(k, 0.0) for k in keys) / 60:5.1f} min"
          + (f" (and {new} without a stored run time)" if new else ""))
slowest = max(seconds, key=seconds.get)
print(f"slowest record: {slowest} ({seconds[slowest]:.0f} s); thresholds {QUICK_SECONDS} s and {HEAVY_SECONDS} s")

# %% [markdown]
# ## 2. A record and its checks
#
# Spasibko et al. (2017) measured the photon-number correlations $g^{(n)}$ of bright squeezed vacuum and the enhancement of
# $n$-photon processes it drives. The record keeps the paper's numbers with their uncertainties and a confidence flag
# (`headline`: stated in the paper; `approximate`: a representative anchor). Each check has a **kind** and, from the
# kind and the source of its parameters, an **evidence class**; a pull is printed where the paper gives an uncertainty.

# %%
ds = get_benchmark("spasibko2017")
print(ds.summary().split("\n")[0])
for name in ("g2_bsv", "g3_bsv", "g4_bsv"):
    qd = ds.quantities[name]
    print(f"  {name}: {qd['value']} +- {qd['uncertainty']} [{qd['confidence']}] ({qd['note']})")
print(f"\n{'check':24s} {'kind':12s} {'class':5s} {'computed':>9s} {'measured':>9s} {'pull':>6s}")
for r in suite["results"]:
    if r.benchmark == "spasibko2017" and r.measured is not None:
        pull = f"{r.pull:6.2f}" if r.pull is not None else "     -"
        print(f"{r.check:24s} {r.kind:12s} {evidence_class(r):5s} {r.computed:9.3f} {r.measured:9.3f} {pull}")

# %% [markdown]
# ## 3. Kinds and evidence classes across the suite
#
# The ten kinds say what a check compares (a closed form, tabulated reference data, a reproduction of a published
# simulation, a prediction with the paper's parameters against a measured value, ...); the evidence classes say what it
# is worth: a closed form (CF) tests the implementation, reproduced data with residuals (RD) and an independent code
# (IC) test the physics, a model with illustrative parameters (MI) only shows a signature; arithmetic identities (AR)
# are counted apart. The dashboard applies a per-kind tolerance to every residual and lists the regressions.

# %%
print(f"{'kind':14s} passed / total")
for kind in KINDS:
    passed, total = suite["by_kind"].get(kind, (0, 0))
    print(f"{kind:14s} {passed:5d} / {total}")
counts = evidence_counts(suite)
print("\nchecks by evidence class:")
for cls, meaning in EVIDENCE_CLASSES.items():
    print(f"  {cls}: {counts[cls]:4d}  {meaning}")
print(f"  AR: {counts['AR']:4d}  arithmetic identities, counted apart")
dash = residual_dashboard(suite["results"])
print(f"\nresiduals: {dash['n_within_tolerance']} within their kind's tolerance, {dash['n_outside_tolerance']} outside; "
      f"largest |pull| {dash['max_abs_pull']:.2f}; regressions {len(dash['regressions'])}")

# %% [markdown]
# A pull needs a published value with its stated uncertainty. The pulls at zero belong to closed forms and reference
# values that the library reproduces exactly: they test a transcription, not a model. The pulls of reproduced data (RD)
# test the model against the measurement and its uncertainty: if the uncertainties are honest and the checks
# independent, about 68 % lie within one and 95 % within two. They are not all independent: nine of them belong to
# `heimerl2024`, whose model has two parameters fitted to the same six Fano factors.

# %%
with_pull = [r for r in suite["results"] if r.pull is not None and np.isfinite(r.pull)]
pulls = np.array([r.pull for r in with_pull])
cls = np.array([evidence_class(r) for r in with_pull])
rd = pulls[cls == "RD"]
print(f"{len(pulls)} checks with a pull, {np.sum(np.abs(pulls) < 1e-6)} of them zero to 1e-6; the {len(rd)} of reproduced data: "
      f"{np.mean(np.abs(rd) <= 1):.0%} within one, {np.mean(np.abs(rd) <= 2):.0%} within two "
      f"(one binomial standard error at 68 %: {np.sqrt(0.683 * 0.317 / len(rd)):.0%})")
rank = np.empty(len(pulls))
rank[np.argsort(pulls)] = np.arange(len(pulls))
fig, ax = plt.subplots()
ax.axhspan(-2, 2, color="0.9")
ax.axhspan(-1, 1, color="0.8")
for c in sorted(set(cls)):
    ax.plot(rank[cls == c], pulls[cls == c], "o", label=c)
ax.set_xlabel("checks with a pull, sorted")
ax.set_ylabel("pull = (computed - measured) / uncertainty")
ax.set_ylim(-2.5, 2.5)
ax.set_title("Pulls of the stored suite (bands: one and two standard deviations)")
ax.legend(title="evidence class", loc="upper left")
fig.tight_layout()

# %% [markdown]
# ## 4. Recompute a record and compare
#
# `run_validation_suite` runs validators in this session. The record `realistic_detectors` holds the detector chain of
# notebook 7.2: crosstalk moments, saturation, homodyne mismatch and electronic noise, and heralding through a realistic
# counter against QuTiP; each check's computed value is its largest deviation. `compare_suites` compares the
# recomputed checks with the stored ones (identical, within the reproduction tolerance, or different) and says whether
# a verdict changed. This is how a stale record is settled.

# %%
why = st["stale"].get("realistic_detectors")
print("stored record: " + ("current" if why is None else "stale, " + "; ".join(f"{n} {h}" for _, n, h in why)))
here = run_validation_suite(keys=["realistic_detectors"])
stored_part = {"results": [r for r in suite["results"] if r.benchmark == "realistic_detectors"]}
cmp = compare_suites(stored_part, here)
for r in here["results"]:
    print(f"  {r.check:52s} {r.computed:.1e} (criterion {r.expected}), passed {r.passed}, {r.kind} {evidence_class(r)}")
print(f"{cmp['checks']} checks compared: {cmp['identical']} identical, {cmp['within']} within the tolerance, "
      f"{len(cmp['differ'])} different; verdicts changed {len(cmp['verdict_changed'])}")

# %% [markdown]
# ## 5. Claims are read from their sources
#
# A number in the papers is a **claim**: it is never typed, but read from a stored certificate, a check's computed value,
# a registered prediction or a count of the suite. Its verdict is mechanical: *supported* when every bound check exists
# and passes with the required evidence classes and every required certificate converged, *not converged* when only a
# certificate is missing, *unsupported* otherwise, with the reasons. The manuscript generator refuses an unsupported claim.

# %%
report = claims_report(suite)
for c, r in zip(CLAIMS, report):
    print(f"{r['id']:28s} {r['verdict']:10s} {r['value']:10.4g}  from {c.source[0]} {c.source[1]}")

# %% [markdown]
# A claim as the `evidence_graph` view draws it: the share of ZnO's interband yield beyond breakdown, supported by its
# certificate and the passing checks of its record. The record's comparison with the measured cutoff of ZnO,
# `solids/cutoff_against_ghimire_2011`, is a limit of validity (the first example of §6) and no check of the suite. The
# verdict reads only the claim's own source and checks; the demonstration below binds a claim to a limit of
# validity.

# %%
viz.mechanism(name="evidence_graph", claim="claim:c4_share")

# %% [markdown]
# What happens to a claim built on a comparison that is not a check: the tenfold enhancement of xenon's harmonics at
# the giant resonance (Pabst and Santra 2013) is not reached by TDCIS once its energy cutoff is converged
# (`tdcis_xenon_hhg/enhancement_within_half_a_decade_at_the_cutoff_30`, a limit of validity of the kind *measurement*).
# A claim that tried to quote it is refused:

# %%
demo = Claim(id="claim:demo", text="TDCIS gives the tenfold enhancement at xenon's giant resonance", location="this notebook",
             source=("check", "tdcis_xenon_hhg/enhancement_within_half_a_decade_at_the_cutoff_30"), macro="demo",
             checks=("tdcis_xenon_hhg/enhancement_within_half_a_decade_at_the_cutoff_30",))
v = claim_verdict(demo, suite)
print(f"verdict: {v['verdict']}; reasons: {v['reasons']}")

# %% [markdown]
# ## 6. A failure has a class, a limit has a kind
#
# `benchmarks.failure_classes` gives every failing check a class. There is one, *cluster*: the computation the check
# needs is a requested long run (`docs/long_runs/requested/specification.md`). No check of the stored suite fails. The
# two that failed in release 3.2.0 each compared two runs of which one was not sound (a TD-CASSCF run whose step was
# unstable, a TDDFT code's runs that failed the acceptance of a run); the runs were repeated, and the comparisons of
# the repeated runs are two limits of validity: helium's harmonics move by 2 dB from CAS(2,5) to CAS(2,9), and the two
# TDDFT codes' ground states differ. A
# comparison outside the documented domain of the model it tests is not a check. `benchmarks.limits` names these limits of validity by kind: an approximate model beyond its
# documented accuracy, a model against a measurement or a published result that it does not reproduce, a registered
# prediction that did not hold, a hypothesis that the data reject, a value without a convergence certificate, and
# independent codes beyond their stated agreement. The suite reports them beside its checks (`suite["limits"]`), and a
# comparison at earlier settings names the comparison that repeats it at converged ones (`limits.REPEATED`).
# `docs/capabilities.md` is generated from these tables, and a capability is claimed only where its checks pass.

# %%
cc = failure_classes.class_counts()
for cls, meaning in failure_classes.CLASSES.items():
    print(f"{cls:10s} {cc[cls]['failures']:3d} failures, {cc[cls]['unconverged']} unconverged: {meaning}")
examples = (("qed_mode_chain", "chain_photon_numbers_match_the_star"), ("tdcis_xenon_hhg", "partners_within_1db"),
            ("tdcasscf_ladder", "ladder_converged_1db_with_cas_2_9"))
for rec, chk in examples:                      # comparisons at earlier settings, and the ones that repeat them
    print(f"\n{rec}/{chk}\n  {limits.status(rec, chk)} by {limits.REPEATED[(rec, chk)]}")
by_kind = limits.counts(suite["limits"])
print(f"\n{suite['n_limits']} limits of validity")
for kind, meaning in limits.KINDS.items():
    print(f"{kind:12s} {by_kind[kind]:3d}: {meaning}")
shown = (("solids", "cutoff_against_ghimire_2011"), ("quantum_orbits", "coulomb_corrected_sfa_within_3_db_of_3d"),
         ("tdcasscf_ladder", "cas_2_5_against_cas_2_9_within_1db"))
for x in limits.rows(suite["limits"]):
    if (x["record"], x["check"]) in shown:
        print(f"\n{x['record']}/{x['check']}\n  {x['kind']}: {x['what']}\n  documented: {x['documented']}")
failed = [r for r in suite["results"] if not r.passed]
unclassified = []
print(f"\n{len(failed)} failing checks in the stored suite")
for r in failed:
    try:
        c = failure_classes.classify(r.benchmark, r.check)
        print(f"\n{r.benchmark}/{r.check}\n  {c['class']}: {c['what']}\n  {c['action']}")
    except KeyError:
        if r.benchmark not in st["extra"]:          # a record the checkout no longer has keeps its old name
            unclassified.append(f"{r.benchmark}/{r.check}")
print(f"\n{len(unclassified)} without a class")

# %% [markdown]
# ## Checks
#
# The bookkeeping of the stored suite is consistent (records, missing and extra ones, tiers) and its counts add up
# (passed, failed, unconverged and skipped make the total), the
# recomputed record passes and keeps every verdict, every claim of the papers is supported, the demonstration claim on
# a limit of validity is refused, every failing check of a current validator has a class, and no limit of validity is
# counted among the checks.

# %%
assert st["records"] == len(suite["entries"]) and set(st["extra"]) <= set(suite["entries"])
assert not set(st["missing"]) & set(suite["entries"])
assert st["current"] == (not (st["stale"] or st["missing"] or st["extra"]))
assert suite["n_passed"] + n_failed == suite["n_total"] == sum(t for _, t in suite["by_kind"].values())
assert status["failed"] == n_failed and sum(status[k] for k in ("passed", "failed", "unconverged", "skipped")) == suite["n_total"]
assert status["passed"] + status["unconverged"] + status["skipped"] == suite["n_passed"]
assert sum(counts[c] for c in EVIDENCE_CLASSES) + counts["AR"] == suite["n_total"]
assert len(tier["full"]) + len(tier["heavy"]) == st["records"] - len(st["extra"]) + len(st["missing"])
assert set(tier["quick"]) <= set(tier["full"])
assert all(r.passed for r in here["results"]) and not cmp["verdict_changed"] and not cmp["missing"]
assert cmp["identical"] + cmp["within"] + len(cmp["differ"]) == cmp["checks"] == len(here["results"])
assert all(r["verdict"] == "supported" for r in report)
assert v["verdict"] == "unsupported" and "limit of validity" in v["reasons"][0]
assert not unclassified and len(failed) == n_failed
assert sum(by_kind.values()) == suite["n_limits"] == len(suite["limits"])
assert not {(r.benchmark, r.check) for r in suite["results"]} & set(limits.LIMITS)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `reproduce.load_stored_suite` gives the release's validation suite with its currency for the installed code (the
#   stale records and why); records (`benchmarks.get_benchmark`) keep the papers' numbers with their confidence, and
#   checks carry a kind, an evidence class, residuals and pulls.
# - `run_validation_suite` and `reproduce.compare_suites` recompute any record and compare it with the stored one; the
#   runner's tiers say what each part of the suite costs.
# - Claims are read from their sources and judged mechanically; failures are classified, limits of validity are
#   reported beside the checks, and the capability page follows from both.
# - Next: the evidence gates of the research directions, registered predictions and the reproduction levels (7.15).
