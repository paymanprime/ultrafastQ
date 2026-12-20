# %% [markdown]
# A number is useful when one can tell what it is, how it was made and how to make it again. ultrafastQ supports this
# at every step:
#
# - **typed results** (`ultrafastq.results`): frozen dataclasses that carry the arrays with their units, a scope
#   statement, a provenance record and the library version;
# - **files** (`ultrafastq.serialization`): a self-describing NeXus-style HDF5 layout (or `npz` without `h5py`) that
#   records the conventions ($\hbar = 1$, vacuum variance 1/2, `xpxp` ordering, atomic units);
# - **recipes** (`ultrafastq.recipes`): a run written as a YAML or JSON document, identified by the SHA-256 hash of its
#   canonical form and rerun with a provenance record;
# - **the provenance registry** (`ultrafastq.provenance`): every model taken from a paper with an arXiv identifier, with
#   its publication status, so that a result resting on an unrefereed preprint says so;
# - **citation** (`ultrafastq.citation`, `uq.cite()`): what to cite for the records and data a session used;
# - **reproduction levels** (`ultrafastq.reproduce`): how every stored result of the papers is recomputed.
#
# **You will learn**
# - what a typed result holds, and that it cannot be edited after the fact;
# - how to write and read results and Gaussian states, and what the file contains;
# - how to hash and rerun a recipe;
# - how a result is marked provisional when its criterion rests on a preprint;
# - how to get the list of references for a session, and what the stored validation suite and the reproduction levels are.
#
# Library modules used: `ultrafastq.results`, `ultrafastq.serialization`, `ultrafastq.recipes`, `ultrafastq.provenance`,
# `ultrafastq.citation`, `ultrafastq.benchmarks`, `ultrafastq.reproduce`, `ultrafastq.viz`.

# %%
import dataclasses
from collections import Counter

import h5py
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Typed results
#
# `run_experiment(..., typed=True)` returns a `Spectrum` instead of a dictionary: the harmonic orders, the
# photon-counting spectrum, the ensemble nodes and weights, the units of each array, a scope statement, the library
# version and a provenance record (library, Python and NumPy versions, platform, UTC time, git commit when the source is
# a repository). Everything else the run returns (the $-25$ dB end, the mean-field and classical spectra, the
# ionization, and the `validity` of the average, notebook 0.8) stays readable as `result["key"]`, so code written for
# the dictionary keeps working. The run is
# single-mode bright squeezed vacuum (BSV) on a hydrogen-like gas jet ($I_p = 0.5$ a.u.) at
# $1.5\times10^{14}$ W/cm$^2$ and 800 nm, averaged over 8 intensity nodes (notebook 0.8): enough for an example of a
# result, not for a converged end (notebook 0.12).

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.results import Spectrum
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0 = intensity_wcm2_to_E0_au(1.5e14)
omega = wavelength_nm_to_omega_au(800.0)
spec = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.5), E0, omega, n_samples=8, typed=True)
print(f"{type(spec).__name__}: {spec.scope}; library {spec.version}")
print("units:", dict(spec.units))
print("provenance record:", sorted(spec.provenance))
print(f"{spec.harmonics.size} orders up to H{spec.harmonics.max():.0f}, {spec.nodes.size} intensity nodes "
      f"(weights sum {spec.weights.sum():.3f}), mean ionization {spec.ionization_fraction:.3f}")
print(f"-25 dB end, read as a dictionary key: H{spec['cutoff']:.1f}; other keys: {', '.join(list(spec.extra)[:6])}, ...")
print(f"validity of the average: {spec['validity']['status']} ({spec['validity']['notes'][0]})")
try:
    spec.scope = "a different experiment"
except dataclasses.FrozenInstanceError as exc:
    print("a typed result is frozen:", exc)

# %% [markdown]
# The run of this section as a setup: single-mode bright squeezed vacuum at $1.5\times10^{14}$ W/cm$^2$ and 800 nm
# on a hydrogen-like gas jet ($I_p = 0.5$ a.u., the jet's default).

# %%
viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.5), run=dict(mean_E0=E0, omega=omega))

# %% [markdown]
# The typed result as `viz.draw` shows it: the strip from its inputs record, the ensemble spectrum against the
# coherent drive of the same mean intensity with their knees, and the 8 nodes; the last line names the producer and
# the library version from the provenance record. The badge reads "outside validity" (✕): beside the validity of the
# average that the result states (the bright limit), the run's own nodes are checked, and the strongest reaches 3.8
# times hydrogen's barrier-suppression intensity.

# %%
viz.draw(spec)

# %% [markdown]
# Four schemas cover the library's outputs: `Spectrum`, `GaussianResult` (a Gaussian or Gaussian-mixture state with
# its statistics), `Certification` (a calibrated test) and `DesignEstimate` (a design number with its unit, band and
# method). A design estimate made by hand: the classical cutoff order $(I_p + 3.17\,U_p)/\omega$ of the run above, with
# $U_p = E_0^2/4\omega^2$, and its band for an intensity known to 5 %.

# %%
from ultrafastq.results import DesignEstimate


def cutoff_order(intensity_wcm2):
    E = intensity_wcm2_to_E0_au(intensity_wcm2)
    return (0.5 + 3.17 * E**2 / (4 * omega**2)) / omega


design = DesignEstimate.from_band("classical cutoff order", cutoff_order(1.5e14),
                                  (cutoff_order(0.95 * 1.5e14), cutoff_order(1.05 * 1.5e14)), "harmonic order",
                                  "three-step law Ip + 3.17 Up, intensity known to 5 %",
                                  parameters={"intensity_wcm2": 1.5e14, "wavelength_nm": 800.0, "Ip_au": 0.5})
print(f"{design.quantity}: {design.value:.2f} ({design.band[0]:.2f} to {design.band[1]:.2f}) {design.unit}; "
      f"method: {design.method}")

# %% [markdown]
# The design estimate as `viz.draw` shows it: the value and its band in harmonic orders, with the method and the
# parameters as stated. A design estimate states no validity, so the badge reads "? no validity statement".

# %%
viz.draw(design)

# %% [markdown]
# ## 2. Files in the NeXus layout
#
# `result.save(path)` writes HDF5 when the name ends in `.h5` (and `h5py` is installed): `/entry` (`NX_class =
# NXentry`, `definition = ultrafastq:<schema>`), `/entry/data` with the arrays and their units as attributes,
# `/entry/instrument/parameters_json` with the scalars and strings, and `/entry/provenance/record_json`.
# `load_result` rebuilds the typed result from the file. The files go to the working directory.

# %%
from ultrafastq.results import load_result

path = spec.save("bsv_spectrum.h5")
with h5py.File(path, "r") as f:
    names = []
    f.visit(names.append)
    print(path, "holds:", ", ".join(names))
    print("  /entry attributes:", {k: str(v) for k, v in f["entry"].attrs.items()})
    print("  /entry/data units:", {k: str(v) for k, v in f["entry/data"].attrs.items() if k.startswith("unit_")})
back = load_result(path)
same = np.array_equal(back.spectrum, spec.spectrum) and np.array_equal(back.weights, spec.weights)
print(f"read back: {type(back).__name__}, arrays identical {same}, end H{back['cutoff']:.1f}, "
      f"provenance identical {back.provenance == dict(spec.provenance)}")
back_npz = load_result(spec.save("bsv_spectrum.npz"))
print("the same through npz:", np.array_equal(back_npz.spectrum, spec.spectrum))
design_back = load_result(design.save("cutoff_design.h5"))
print(f"design estimate read back: band ({design_back.band[0]:.2f}, {design_back.band[1]:.2f}), "
      f"parameters {design_back.parameters}")

# %% [markdown]
# The setup drawn from the file: `load_result` restores the inputs record with the arrays, so `viz.setup_of` draws
# the run from `bsv_spectrum.h5` alone.

# %%
viz.setup_of(back)

# %% [markdown]
# The file needs no ultrafastQ to be read. The figure below takes the arrays and their units from the file with `h5py`
# alone, and marks the $-25$ dB end stored with the parameters.

# %%
import json

with h5py.File(path, "r") as f:
    h_file, s_file = f["entry/data/harmonics"][()], f["entry/data/spectrum"][()]
    unit_h, unit_s = str(f["entry/data"].attrs["unit_harmonics"]), str(f["entry/data"].attrs["unit_spectrum"])
    stored_end = json.loads(f["entry/instrument/parameters_json"][()])["extra"]["cutoff"]
fig, ax = plt.subplots()
ax.semilogy(h_file, s_file / s_file.max(), lw=0.8, label="ensemble spectrum read from bsv_spectrum.h5")
ax.axvline(stored_end, color="k", ls="--", lw=0.8, label=f"stored -25 dB end, H{stored_end:.1f}")
ax.set(xlim=(0, 100), ylim=(1e-8, 2), xlabel=f"harmonic ({unit_h})", ylabel=f"spectrum / max\n[{unit_s}]",
       title="Single-mode BSV on hydrogen, 1.5e14 W/cm$^2$, 800 nm, 8 nodes")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Gaussian states have their own pair, `save_state` and `load_state`. The file records the conventions as attributes,
# so that a reader with another convention (vacuum variance 1, or `xxpp` ordering) can convert. Here a two-mode
# squeezed vacuum with $r = 0.5$, with a free-form provenance note.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.serialization import load_state, read_provenance, save_state

tmsv = MultimodeGaussianState.two_mode_squeezed(0.5)
state_path = save_state(tmsv, "tmsv.h5", provenance={"what": "two-mode squeezed vacuum, r = 0.5"})
with h5py.File(state_path, "r") as f:
    conventions = {k: (v.item() if hasattr(v, "item") else str(v)) for k, v in f["entry/data"].attrs.items()}
print("conventions in the file:", conventions)
loaded = load_state(state_path)
print(f"covariance identical {np.array_equal(loaded.cov, tmsv.cov)}; provenance: {read_provenance(state_path)}")

# %% [markdown]
# ## 3. Recipes: a run as a document
#
# A recipe names the driver and the medium (resolved through the plugin registry, so third-party classes work too,
# notebook 0.14), the intensity, the wavelength, the ensemble mode and the number of nodes. `recipe_hash` is the
# SHA-256 of its canonical JSON (sorted keys, no spaces): the same recipe gives the same hash in any key order, and any
# change of a parameter gives another. Numbers in a YAML recipe are read as JSON reads them (`1.5e14` is a float), so
# the YAML and the JSON form of a recipe have the same hash. `run_recipe` runs it and attaches the provenance record
# with the hash.

# %%
from ultrafastq.recipes import canonical_json, load_recipe, recipe_hash, run_recipe

with open("bsv_hydrogen.yaml", "w") as f:
    f.write("driver: {type: BSVDriver, args: {n_modes: 1}}\n"
            "medium: {type: GasJet, args: {Ip: 0.5}}\n"
            "intensity_wcm2: 1.5e14\n"
            "wavelength_nm: 800\n"
            "mode: intensity\n"
            "n_samples: 8\n")
recipe = load_recipe("bsv_hydrogen.yaml")
print("canonical form:", canonical_json(recipe))
h = recipe_hash(recipe)
print("SHA-256:", h)
with open("bsv_hydrogen.json", "w") as f:
    json.dump(recipe, f, indent=1)
from_json = load_recipe("bsv_hydrogen.json")
print("the JSON form, same hash:", recipe_hash(from_json) == h)
reordered = dict(reversed(list(recipe.items())))
print("keys in reverse order, same hash:", recipe_hash(reordered) == h)
print("one node more:", recipe_hash(dict(recipe, n_samples=9))[:16], "...  5 % more intensity:",
      recipe_hash(dict(recipe, intensity_wcm2=1.05 * 1.5e14))[:16], "...")

# %%
rerun = run_recipe(recipe)
prov = rerun["provenance"]
print({k: prov[k] for k in ("library", "version", "python", "numpy", "recipe_hash")})
print(f"the recipe reproduces the typed run: spectra identical {np.array_equal(rerun['spectrum'], spec.spectrum)}, "
      f"end H{rerun['cutoff']:.1f}")

# %% [markdown]
# ## 4. The provenance registry
#
# `provenance.PREPRINTS` holds every model or criterion the library takes from a paper with an arXiv identifier
# (and a few others): title, authors, year, status (`preprint` or `published`, with the journal and DOI), the date of
# the last check and the modules that use it. `stamp(*ids)` gives the provenance fields of a result whose criterion
# rests on those papers: `provisional` is true unless every one is published, and an unregistered identifier is listed
# as such. Two examples: the BSV-driven harmonic generation of Rasputnyi et al. (Nat. Phys. 2024), and the strongly
# driven Jaynes-Cummings harmonics of Suman et al. (2026, a preprint).

# %%
from ultrafastq import provenance

counts = Counter(entry["status"] for entry in provenance.PREPRINTS.values())
print(f"{len(provenance.PREPRINTS)} registered references: {counts['published']} published, {counts['preprint']} preprints")
for key in ("2403.15337", "2609.06480"):
    e = provenance.PREPRINTS[key]
    print(f"  {key}: {e['authors'].split(',')[0]} et al. ({e['year']}), '{e['title']}', {e['status']}; used by {', '.join(e['used_by'])}")
stamps = {"published": provenance.stamp("2403.15337"), "preprint": provenance.stamp("2609.06480"),
          "both": provenance.stamp("2403.15337", "2609.06480"), "unregistered": provenance.stamp("2403.15337", "9999.00001")}
for label, st in stamps.items():
    print(f"{label:12s}: provisional {st['provisional']!s:5s} | {st['provenance']} | {st['provenance_note']}")
print("unregistered identifiers:", stamps["unregistered"]["unregistered_ids"])

# %% [markdown]
# ## 5. What to cite
#
# The library notes what a session uses: the validation records it runs, the questions it asks (with the records of
# their evidence), the measured datasets it loads and the plugins it registers. `uq.cite()` turns that into the list of
# references: the article on the library, the release, and the source paper of every record and dataset, with its DOI
# and a `[preprint]` mark where it applies. Here the session runs one validation record, `spasibko2017` (multiphoton
# effects of BSV, Spasibko et al., PRL 2017): the normalized moments $g^{(n)} = (2n-1)!!$ of single-mode BSV against
# the measured ones.

# %%
from ultrafastq import citation
from ultrafastq.benchmarks import run_validation_suite

citation.reset()
suite = run_validation_suite(keys=["spasibko2017"])
print(f"record spasibko2017: {suite['n_passed']}/{suite['n_total']} checks pass, by kind {suite['by_kind']}")
for r in suite["results"][:3]:
    print(f"  {r.check}: computed {r.computed:.2f}, {r.expected}")
print("noted in this session:", citation.used())
print()
print(uq.cite())

# %%
bib = uq.cite("bibtex")
print(bib)

# %% [markdown]
# ## 6. The stored validation suite and the reproduction levels
#
# Every number of the library's papers comes from stored results. The validation suite of the release is one of them:
# every check of every benchmark record, each with its kind (`analytic`, `reference`, `quantitative`, ...).
# `reproduce.load_stored_suite` reads it; a check that fails is registered as a known failure with its reason
# (`ultrafastq.benchmarks.validation.KNOWN_FAILURES`, and `docs/capabilities.md`; this release has none). `reproduce.LEVELS` are the four
# levels of reproduction, and `plan(level)` lists the steps of one with the estimated minutes of its rules. These
# functions read the manifest and the stored files of a checkout of the repository (where the tutorials live); an
# installed package has none and they say so. From the command line: `ultrafastq reproduce paper --level N`.

# %%
from ultrafastq import reproduce

stored = reproduce.load_stored_suite(check=False)
print(f"stored suite: {stored['stored']['records']} records computed with {', '.join(stored['stored']['versions'])}; "
      f"{stored['n_passed']} of {stored['n_total']} checks pass, {len(stored['known_failures'])} are registered known "
      f"failures, and no other check fails: {stored['all_passed_except_known']}")
print("  " + "; ".join(f"{kind} {p}/{t}" for kind, (p, t) in stored["by_kind"].items()))
for level, what in reproduce.LEVELS.items():
    print(f"L{level}: {what}")
rules = reproduce.plan(2)
estimate = sum(step.get("estimate_min") or 0 for step in rules)
print(f"L2 has {len(rules)} steps, whose estimated times add up to about {estimate / 60:.0f} hours on a workstation; "
      f"the first: {rules[0]['step']}, {rules[0]['estimate_min']} min ({rules[0]['what']})")
print("a stored result that no rule recomputes is one of:", ", ".join(reproduce.STORED_KINDS))

# %% [markdown]
# ## Checks
#
# The typed result's fields, its validity and its frozenness, the identical round trips through HDF5 and npz
# (spectrum, state, design estimate, provenance), the conventions in the state file, the recipe hash (the same for the
# YAML and the JSON form and in any key order, sensitive to every value), the rerun identical to the typed run, the
# provisional flags, the record's moments 3, 15 and 105 with the paper's DOI in the citation, and the stored suite's
# bookkeeping.

# %%
assert isinstance(spec, Spectrum) and spec.version == uq.__version__ and spec.units["harmonics"] == "order"
assert {"library", "version", "timestamp_utc"} <= set(spec.provenance) and spec.nodes.size == 8
assert spec["validity"]["status"] == "bright-limit"
assert abs(design.value - 27.11) < 0.01 and design.band[0] < design.value < design.band[1]
assert same and back.provenance == dict(spec.provenance) and np.array_equal(back_npz.spectrum, spec.spectrum)
assert design_back.band == design.band and design_back.parameters == design.parameters
assert np.array_equal(s_file, spec.spectrum) and stored_end == spec["cutoff"] and unit_h == "order"
assert conventions["vacuum_variance"] == 0.5 and conventions["quadrature_ordering"] == "xpxp"
assert np.array_equal(loaded.cov, tmsv.cov) and read_provenance(state_path) == {"what": "two-mode squeezed vacuum, r = 0.5"}
assert isinstance(recipe["intensity_wcm2"], float) and recipe["intensity_wcm2"] == 1.5e14 and len(h) == 64
assert recipe_hash(from_json) == recipe_hash(reordered) == h
assert recipe_hash(dict(recipe, n_samples=9)) != h and recipe_hash(dict(recipe, intensity_wcm2=1.05 * 1.5e14)) != h
assert prov["recipe_hash"] == h and np.array_equal(rerun["spectrum"], spec.spectrum)
assert not stamps["published"]["provisional"] and stamps["preprint"]["provisional"] and stamps["both"]["provisional"]
assert stamps["unregistered"]["unregistered_ids"] == ["9999.00001"]
g = {r.check: r.computed for r in suite["results"]}
assert suite["all_passed"] and all(abs(g[f"bsv_g{n}"] - v) < 1e-9 for n, v in ((2, 3), (3, 15), (4, 105)))
assert "spasibko2017" in citation.used()["record"] and "10.1103/PhysRevLett.119.223603" in uq.cite()
assert f"version = {{{uq.__version__}}}" in bib
assert stored["n_passed"] + len(stored["known_failures"]) == stored["n_total"] and stored["all_passed_except_known"]
assert list(reproduce.LEVELS) == [0, 1, 2, 3]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `typed=True` and the schemas of `ultrafastq.results` give frozen results with units, scope, version and provenance;
#   dictionary-style access keeps old code working.
# - `result.save` / `load_result` and `save_state` / `load_state` write and read the NeXus-style layout, HDF5 or npz,
#   with the conventions recorded in the file.
# - A recipe, in YAML or JSON alike, is identified by `recipe_hash` and rerun by `run_recipe`, which stamps the hash
#   into the provenance.
# - `provenance.stamp` marks a result provisional when its criterion rests on a preprint; `provenance_report` lists the
#   registry.
# - `uq.cite()` lists what to cite for the records, questions, datasets and plugins of the session.
# - `reproduce` holds the stored suite and the four reproduction levels.
# - Next: extending the library with plugins (notebook 0.14). The validation records and evidence classes in depth:
#   chapter 7 ([Detection, inference and evidence](../07_detection_inference_evidence/README.md)).
