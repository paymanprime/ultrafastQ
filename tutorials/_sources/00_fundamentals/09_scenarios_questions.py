# %% [markdown]
# The objects of the previous notebooks are the vocabulary; a *scenario* is a sentence. `ultrafastq.scenario` states a
# strong-field quantum-optics situation in one validated, hashable description: the driving field (`DriverSpec`), the
# emitter and its model (`TargetSpec`), the macroscopic medium (`MediumSpec`), the detector (`DetectorSpec`) and any
# further conditions. Presets record published experiments field by field, saying where every value comes from.
# `ultrafastq.questions` then answers registered physics questions on a scenario with `ask`, and every answer carries
# its uncertainty budget, a validity report, the route that produced it, its convergence certificates on request,
# its provenance and the validation evidence behind the capability.
#
# **You will learn**
# - how specs are normalized against registered schemas, refuse what is not physical or not modelled, and hash to a
#   fingerprint;
# - how a scenario builds the driver, medium and detector of notebooks 0.6 and 0.8;
# - presets of published experiments, the source note of each field, and templates with unstated values;
# - the question registry, `ask`, and how to read an answer: value, budget, validity, route validity, certificates,
#   evidence and provenance; and the refusals of a question that does not apply.
#
# The seven direction showcases (one certified question per research direction) are in the chapters that own the
# physics; this notebook uses a generic question to show the machinery.
#
# Library modules used: `ultrafastq.scenario`, `ultrafastq.questions`, `ultrafastq.experiment`, `ultrafastq.viz`.

# %%
import textwrap

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq.scenario import (DetectorSpec, DriverSpec, MediumSpec, Scenario, TargetSpec, get_kind, list_kinds,
                                 list_presets, preset_notes)
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Specs, schemas and normalization
#
# Each part has a *kind* registered with a parameter schema (types, defaults, bounds, allowed values). A spec is
# normalized on construction: defaults are filled, including those that depend on the rest of the spec (argon, a
# p-shell atom, gets the PPT rate for p electrons by default), and the carrier given as a wavelength is converted
# exactly ($\hbar\omega = hc/\lambda$). Derived quantities follow: the field amplitude, $U_p$, the period, the total
# sin$^2$ duration and its intensity FWHM.

# %%
print("registered kinds:")
for category in ("driver", "target", "medium", "detector"):
    print(f"  {category:8s}", ", ".join(name for _, name in list_kinds(category)))
drive = DriverSpec("bsv", 1.5e14, wavelength_nm=800.0, n_cycles=8, params={"n_modes": 1})
atom = TargetSpec("atom", "Ar", "sfa")
print("\n", drive, "\n", atom, sep="")
print(f"E0 = {drive.E0_au:.5f} a.u., Up = {drive.ponderomotive_au * 27.211386:.3f} eV, photon {drive.photon_energy_ev:.4f} eV, "
      f"period {drive.period_fs:.4f} fs, duration {drive.duration_fs:.2f} fs, intensity FWHM {drive.intensity_fwhm_fs:.3f} fs")
from_fwhm = DriverSpec.from_fwhm("coherent", 1e14, 25.0, wavelength_nm=1600.0)
print(f"from_fwhm(25 fs at 1600 nm): n_cycles = {from_fwhm.n_cycles:.4f}, FWHM back {from_fwhm.intensity_fwhm_fs:.4f} fs")

# %% [markdown]
# The scenario that section 2 composes from these two specs, with a 1 mm argon jet and a photon-number-resolving
# detector of efficiency 0.5, drawn from its specs: each value with its mark, `(default)` where it equals the
# schema's default, whether the specs give it or the schema fills it in.

# %%
Scenario(drive, atom, MediumSpec("gas_jet", {"pressure_mbar": 50.0, "length_mm": 1.0, "waist_um": 30.0}),
         DetectorSpec("pnr", {"efficiency": 0.5}), label="argon under BSV").draw()

# %% [markdown]
# A spec that is not physical, or that asks for a model the library does not have, is refused at construction, with
# the reason. (Krypton has no published single-active-electron potential in the library; its runs use Hartree-Fock and
# TDCIS, chapter 10.)

# %%
attempts = {"a misspelt parameter": lambda: DriverSpec("bsv", 1e14, wavelength_nm=800, params={"n_mode": 2}),
            "zero Schmidt modes": lambda: DriverSpec("bsv", 1e14, wavelength_nm=800, params={"n_modes": 0}),
            "a negative intensity": lambda: DriverSpec("bsv", -1e14, wavelength_nm=800),
            "hydrogen's exact rates for argon": lambda: TargetSpec("atom", "Ar", "sfa", {"rate_model": "ppt_exact"}),
            "p-shell rates for helium": lambda: TargetSpec("atom", "He", "sfa", {"rate_model": "ppt_p"}),
            "a 3D TDSE of krypton": lambda: TargetSpec("atom", "Kr", "tdse3d")}
for what, make in attempts.items():
    try:
        make()
        print(f"{what}: accepted")
    except ValueError as exc:
        print(f"{what:34s} refused: {exc}")

# %% [markdown]
# ## 2. Scenarios, fingerprints and builders
#
# A `Scenario` joins the parts. Its `fingerprint()` is the SHA-256 of the canonical JSON of the normalized scenario
# (the `label` is left out), so two descriptions of the same physics hash the same, whatever defaults they spelled
# out, and any change of physics changes the hash. The fingerprint keys the run store and the prediction registry.
# `with_` copies a scenario with parts or driver fields replaced; `to_json` and `from_json` round-trip it.

# %%
sc = Scenario(drive, atom, label="argon under BSV")
same = Scenario(DriverSpec("bsv", 1.5e14, wavelength_nm=800.0, n_cycles=8.0, params={"n_modes": 1, "statistics": "degenerate"}),
                TargetSpec("atom", "Ar", "sfa", {"rate_model": "ppt_p", "depletion": True}), label="another label")
brighter = sc.with_(mean_intensity_wcm2=2e14)
print(f"fingerprint          {sc.fingerprint()[:24]}...")
print(f"same physics, spelt out: {same.fingerprint()[:24]}...  equal: {sc.fingerprint() == same.fingerprint()}")
print(f"2e14 W/cm^2:          {brighter.fingerprint()[:24]}...  equal: {sc.fingerprint() == brighter.fingerprint()}")
print("JSON round trip keeps the fingerprint:", Scenario.from_json(sc.to_json()).fingerprint() == sc.fingerprint())

# %% [markdown]
# `build()` returns the library objects: the driver, the single-emitter medium, the detector as a POVM (notebook 0.6),
# the mean field and carrier in atomic units, the duration, and the medium's geometry in SI units. Here a gas jet and a
# photon-number-resolving detector are added, and the built driver and medium go straight into `run_experiment`
# (notebook 0.8).

# %%
from ultrafastq.experiment import run_experiment

full = sc.with_(medium=MediumSpec("gas_jet", {"pressure_mbar": 50.0, "length_mm": 1.0, "waist_um": 30.0}),
                detector=DetectorSpec("pnr", {"efficiency": 0.5}))
built = full.build()
print(f"driver   {built.driver}")
print(f"medium   {built.medium}")
print(f"detector POVM {built.detector.name!r} with pre-channels {[ch.name for ch in built.detector.pre]}, "
      f"efficiency {built.detector.pre[0].eta}")
print(f"geometry {{{', '.join(f'{k}: {v:.4g}' for k, v in built.geometry.items())}}}")
out = run_experiment(built.driver, built.medium, built.E0_au, built.omega_au, n_samples=12, n_cycles=built.n_cycles)
print(f"12-node ensemble end H{out['cutoff']:.1f} (an illustration: notebook 0.12) against the mean field's "
      f"H{out['classical_cutoff']:.1f}; ionization fraction {out['ionization_fraction']:.3f}")

# %% [markdown]
# The 12-node run as `viz.draw` shows a result: the strip from the run's record, the ensemble against the coherent
# drive of the same mean intensity with their knees, and the weights of the nodes. The badge reads "outside validity"
# (✕): the average of squeezed light over its Husimi function holds in the bright limit, but the strongest node
# reaches 2.5 times the target's barrier-suppression intensity, where the strong-field approximation fails.

# %%
viz.draw(out)

# %% [markdown]
# ## 3. Presets: published experiments, field by field
#
# `Scenario.preset(name)` builds a registered scenario of a published experiment, and `preset_notes(name)` gives the
# source of every field: `stated` (the paper's value as the library records it), `derived` (computed from stated
# values), `assumption` (a named modelling choice) or `unstated`. Nothing is guessed: a value the records do not state
# stays `UNSTATED`, `Scenario.unstated()` lists it, and a question refuses to run until it is set.

# %%
for p in list_presets():
    print(f"  {p['name']:20s} {p['reference']}")
name = "rasputnyi2024-LN"
ras = Scenario.preset(name)
print(f"\n{ras.label}\n  driver {ras.driver.kind}, {ras.driver.mean_intensity_wcm2:.3g} W/cm^2 at {ras.driver.wavelength:.0f} nm, "
      f"{ras.driver.intensity_fwhm_fs:.1f} fs FWHM; target {ras.target.species}")
for field, note in preset_notes(name).items():
    print(f"  {field:38s} {note}")

# %% [markdown]
# The preset drawn: every value carries its source note (stated, derived, assumption), the assumed ones framed, and
# the detector the records leave unstated is a dashed box marked `?`.

# %%
ras.draw()

# %%
template = Scenario.preset("heimerl2024")
print("heimerl2024 leaves unstated:", template.unstated())
filled = template.with_(mean_intensity_wcm2=1e12, n_cycles=8.0)    # the BSV: 1600 nm and one mode, as stated
print("after with_(...):           ", filled.unstated())

# %% [markdown]
# The template and the filled template side by side: the intensity and the number of cycles, unstated (`?`) in the
# first, are given in the second (the cycles, 8, equal the schema's default and are marked so); the tip's work
# function and enhancement stay unstated, and the records name no detector.

# %%
display(template.draw(), filled.draw())

# %% [markdown]
# ## 4. The question registry
#
# Every question is registered with its direction (`clamp` for the clamp of the library's paper, and the seven research
# directions of `questions.DIRECTIONS`), its typed inputs, the scenario requirements and models it accepts, its routes, an answer function, an
# optional certifier, and the validation records that back it. `list_questions()` is the catalogue, with that evidence
# counted by class (`benchmarks.dashboard.EVIDENCE_CLASSES`): CF, a closed form reproduced by the library; MP, a model
# with published parameters or against a reported number; RD, reproduced data with residuals; IC, a model against an
# independent code; XR, stored outputs of an independent code; MI, a model with illustrative parameters; AR, an
# arithmetic identity.

# %%
from ultrafastq.questions import DIRECTIONS, QuestionNotApplicable, ask, get_question, list_questions

rows = list_questions()
print(f"{len(rows)} questions in {len(DIRECTIONS)} directions")
for r in rows:
    ev = ", ".join(f"{k} {v}" for k, v in r["evidence"].items() if v)
    print(f"  {r['direction']:3s} {r['name']:30s} certifiable {str(r['certifiable']):5s} evidence: {ev}")

# %% [markdown]
# ## 5. Asking a question
#
# `certification_budget` asks how many measurement events per setting are needed to certify a variance reduction
# (squeezing) when every event carries additive noise: the closed form of the sample-variance test, at a confidence of
# `k_sigma` standard deviations and a statistical power. Its inputs: `rho`, the ratio of the vacuum variance to the
# noise variance per event, and `squeezing_fraction`, the relative variance reduction to certify. With
# `certify=True` it checks the closed form against simulated certifications (a Monte Carlo of 400 trials with a seed).

# %%
q = get_question("certification_budget")
print(f"{q.name} ({q.direction}): {q.summary}")
print("inputs and defaults:", {k: ("required" if type(p.default) is object else p.default) for k, p in q.inputs.items()})
answer = ask("certification_budget", Scenario.preset("argon-bsv"), rho=1.0, squeezing_fraction=0.3, certify=True)
print("\n" + answer.summary())
print("(a closed form has no statistical or numerical contribution, so its budget is empty: -0/+0)")

# %% [markdown]
# How to read an answer:
#
# - `value`, `units` and `uncertainty` (a `uq.Budget`, notebook 0.12);
# - `validity`: the question's own diagnostics as (value, threshold, passed), and a verdict;
# - `route` and `route_validity`: how the answer was computed, and the conditions of that route on this scenario;
# - `certificates`: the convergence or cross-check records made with `certify=True`;
# - `evidence`: the validation records behind the capability and their checks by class;
# - `provenance`: library version, scenario fingerprint, inputs, route choice and time; `extra`: question-specific
#   numbers.

# %%
def show(a):
    print(f"value {a.value:.1f} {a.units}; validity verdict {a.validity.verdict}")
    for name, (value, threshold, ok) in a.validity.diagnostics.items():
        print(f"  validity diagnostic  {name}: {value} (threshold {threshold}) {'ok' if ok else 'FAILS'}")
    print(f"route {a.route!r}; route validity {a.route_validity.verdict}")
    for name, (value, threshold, ok) in a.route_validity.diagnostics.items():
        print(f"  route condition      {name}: {value:.4g} (threshold {threshold}) {'ok' if ok else 'FAILS'}")
    print(f"  route assumptions    {a.route_validity.note}")
    for c in a.certificates:
        print(f"certificate {c.parameter}: {list(c.schedule)} -> {[round(x, 1) for x in c.observable]}, "
              f"tolerance {c.tolerance:.1f}, converged {c.converged}")
        print(f"  {c.note}")
    print("evidence:", {k: v for k, v in a.evidence["by_class"].items() if v}, "from", a.evidence["records"])
    print("provenance:", {k: a.provenance[k] for k in ("library", "question", "route", "model")},
          "scenario", a.provenance["scenario"][:16] + "...")
    print("extra:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.extra.items() if k != "scope"})


show(answer)

# %% [markdown]
# The answer depends on the inputs as the closed form says: the events scale as $1/f^2$ for a small squeezing fraction
# $f$, and noise (small `rho`) multiplies them. A scan over `squeezing_fraction` for three noise levels:

# %%
fractions = np.array([0.1, 0.2, 0.3, 0.5, 0.7])
fig, ax = plt.subplots()
scan = {}
for rho in (0.3, 1.0, 10.0):
    scan[rho] = [ask("certification_budget", Scenario.preset("argon-bsv"), rho=rho, squeezing_fraction=float(f)).value
                 for f in fractions]
    ax.loglog(fractions, scan[rho], "o-", label=f"rho = {rho}")
ax.loglog(fractions, scan[1.0][0] * (fractions / fractions[0]) ** -2, "k:", lw=1, label=r"$\propto f^{-2}$")
ax.set(xlabel="squeezing fraction to certify $f$", ylabel="events per setting", title="certification_budget answers")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 6. When a question does not apply
#
# `ask` checks the scenario before it runs anything: a template with unstated values, a model the question does not
# run on, or an unknown input are refused with the reason.

# %%
refusals = {"a template (unstated fields)": lambda: ask("certification_budget", template, rho=1.0),
            "a model the question does not run on": lambda: ask("electron_number_statistics", sc),
            "an unknown input": lambda: ask("certification_budget", sc, rho=1.0, efficiency=0.5)}
for what, call in refusals.items():
    try:
        call()
    except (QuestionNotApplicable, ValueError) as exc:
        print(f"{what}:\n" + textwrap.fill(f"{type(exc).__name__}: {exc}", 112, initial_indent="  ", subsequent_indent="    "))

# %% [markdown]
# ## Checks
#
# The normalization defaults, the derived duration law, equal fingerprints for equal physics and different ones
# otherwise, the built objects, the preset notes, the answer's certificate and validity, the $f^{-2}$ scaling of the
# budget at small $f$, and the refusals.

# %%
assert dict(atom.params)["rate_model"] == "ppt_p" and dict(drive.params)["statistics"] == "degenerate"
assert abs(drive.intensity_fwhm_fs - 0.364057 * drive.duration_fs) < 1e-4
assert abs(from_fwhm.intensity_fwhm_fs - 25.0) < 1e-9
assert sc.fingerprint() == same.fingerprint() != brighter.fingerprint()
assert built.detector.pre[0].eta == 0.5 and abs(built.geometry["pressure_bar"] - 0.05) < 1e-12
assert out["cutoff"] > out["classical_cutoff"]
notes = preset_notes(name)
assert all(n.split(":")[0] in ("stated", "derived", "assumption", "unstated") for n in notes.values())
assert len(template.unstated()) == 4 and filled.unstated() == ["target.params.enhancement", "target.params.work_function_ev"]
assert answer.validity.verdict == "valid" and answer.route_validity.verdict == "valid"
assert answer.certificates and all(c.converged for c in answer.certificates)
assert abs(answer.certificates[0].observable[1] / answer.value - 1) < 0.15
assert scan[1.0][0] / scan[1.0][1] > 3.0                 # halving f costs more than three times the events
assert all(np.all(np.diff(scan[rho]) < 0) for rho in scan) and scan[0.3][2] > scan[1.0][2] > scan[10.0][2]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `DriverSpec`, `TargetSpec`, `MediumSpec` and `DetectorSpec` are validated against registered kinds; a `Scenario`
#   has a fingerprint, round-trips through JSON and builds the library objects.
# - Presets record published experiments with the source of every field; templates list what they leave unstated.
# - `ask(question, scenario, ..., certify=True)` returns an `Answer` with value, budget, validity, route validity,
#   certificates, evidence and provenance, and refuses scenarios it does not apply to.
# - The certified showcases of the directions: the quantum state of the harmonics and the back-action on the driver in
#   chapter 2 ([Quantum HHG](../02_quantum_hhg/README.md)), photoelectrons in chapter 6, solids in chapter 4,
#   molecules in chapter 10, collective effects in chapter 5, attosecond metrology in chapter 3. Next: which model level to use,
#   and how the library decides (notebook 0.10).
