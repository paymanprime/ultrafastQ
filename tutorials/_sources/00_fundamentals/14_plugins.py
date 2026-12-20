# %% [markdown]
# ultrafastQ can be extended without editing it. A **plugin** is an object that satisfies one of the fifteen protocols of
# the plugin API (a driver, a medium, a detector, a state representation, a response model, a scaling law, a question,
# a measured dataset, ...), declares a **manifest** (its kind, its place in the model hierarchy, its approximations and
# capabilities, and its evidence) and passes the **contract harness**: the protocol's members, the behaviour its kind
# promises, and its evidence run. The plugin API has its own version, `PLUGIN_API = "1.0"`: within a major version the
# protocols only grow. A registered plugin is used by the library like its own classes, in `run_experiment` and in
# recipes, and `uq.cite()` credits it.
#
# **You will learn**
# - the fifteen kinds, their members, and the library's own implementations of each;
# - what conformance and the contract check for a medium and a driver;
# - how to write a plugin from the template, register it and check it with its evidence;
# - how to use a plugin medium in `run_experiment` and in a recipe;
# - what the harness and the registry refuse, the plugin catalogue, and entry-point discovery.
#
# Library modules used: `ultrafastq.plugins`, `ultrafastq.experiment`, `ultrafastq.recipes`, `ultrafastq.citation`, `ultrafastq.viz`.

# %%
import inspect
import sys

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import citation, plugins
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}, plugin API {plugins.PLUGIN_API}")

# %% [markdown]
# ## 1. Fifteen kinds of plugin
#
# `PROTOCOLS` maps each kind to a runtime-checkable protocol; `protocol_members(kind)` lists what an object of that kind
# must have, and `builtin_catalogue()` the library's own implementations of the kinds that have a registry (the
# validators are the records of the validation suite; the representations are the nodes of the conversion lattice of
# notebook 0.3).

# %%
builtin = plugins.builtin_catalogue()
print(f"{'kind':22s} {'built-in':>8s}   members")
for kind in plugins.PROTOCOLS:
    n = len(builtin[kind]) if kind in builtin else "-"
    print(f"{kind:22s} {n!s:>8s}   {', '.join(plugins.protocol_members(kind))}")
print("built-in media:", ", ".join(builtin["medium"]))
print("built-in representations:", ", ".join(builtin["representation"]))

# %% [markdown]
# ## 2. Conformance and the contract
#
# `check_plugin(obj, kind)` checks the protocol's members. `contract_check(obj, kind)` also runs the behaviour the kind
# promises. For a medium: the four response keys (`harmonics`, `spectrum`, `amplitude`, `ionization_fraction`), the
# harmonics and the spectrum on one axis, a finite non-negative spectrum, an ionization fraction in $[0, 1]$, two calls
# that agree, and a batch equal to its single responses. For a driver: a normalized amplitude distribution, samples
# reproducible with a seeded generator, and a photon distribution that is non-negative and sums to at most one. The
# library's own media and drivers keep these contracts. They are not plugins and have no manifest: the report says
# that none was given, and its verdict comes from the protocol and the contract.

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.media import GasJet

print("GasJet as a medium:", plugins.check_plugin(GasJet(Ip=0.5), "medium"))
print("a bare object as a medium:", plugins.check_plugin(object(), "medium"))
builtin_reports = {}
for obj, kind in ((GasJet(Ip=0.5), "medium"), (BSVDriver(n_modes=1), "driver")):
    rep = plugins.contract_check(obj, kind, evidence=False)
    builtin_reports[type(obj).__name__] = rep
    print(f"{type(obj).__name__}, contract_check without a manifest:")
    print(plugins.contract_text(rep))

# %% [markdown]
# ## 3. A plugin from the template
#
# `new_plugin(name, outdir)` (or `ultrafastq plugin new NAME` on the command line) writes a complete plugin package:
# a medium, its validation record, its manifest (in `pyproject.toml` and as `PLUGIN_MANIFEST` in the module), tests
# against the contract, continuous integration against the latest and the development version of the library, and the
# entry point that makes it discoverable once installed. The template's medium is a plateau model: odd harmonics of
# equal strength up to the three-step cutoff $N_c = (I_p + 3.17\,U_p)/\omega$ and an exponential fall beyond it, with
# a decay length `fall` in harmonic orders. The package goes to the working directory.

# %%
written = plugins.new_plugin("ultrafastq-plateau", ".")
print("written:", ", ".join(str(p) for p in written))
manifest = plugins.read_manifest("ultrafastq-plateau/pyproject.toml")
for key, value in manifest.as_dict().items():
    print(f"  {key:15s} {value}")
print("problems with the manifest:", manifest.problems())

# %% [markdown]
# The package is not installed here, so its source directory goes on the path (an installed plugin, `pip install -e
# ultrafastq-plateau`, needs no path). This is the medium the template wrote; a real plugin replaces the model and keeps
# the response keys, the manifest and a validation record.

# %%
sys.path.insert(0, "ultrafastq-plateau/src")
import ultrafastq_plateau

print(inspect.getsource(ultrafastq_plateau.PlateauMedium))

# %% [markdown]
# ## 4. Register and check
#
# The plugin's `register()` (the function its entry point names) registers the medium, as its class under the name
# `ultrafastq_plateau.PlateauMedium`, its validation record, and its card in the visual layer (`register_drawing()`;
# drawing is library API, not plugin API, so the harness does not check it). `contract_check(..., manifest=path)` then
# validates the manifest, checks the protocol and the medium's contract, and runs the evidence: the plugin's own record
# (a closed-form check, evidence class CF: the plateau ends at the three-step cutoff) and its test file, located beside
# the manifest and run with pytest in a new interpreter. A test the harness cannot find or run, or one that fails, fails
# the evidence. One of the four tests checks the plugin with the harness itself; inside the harness's run the harness
# starts no second one. Another draws the medium's card.

# %%
print("register():", ultrafastq_plateau.register())
report = plugins.contract_check(ultrafastq_plateau.PlateauMedium(), manifest="ultrafastq-plateau/pyproject.toml")
print(plugins.contract_text(report))

# %% [markdown]
# ## 5. Using the plugin
#
# A registered medium works wherever a built-in one does. With a coherent driver at $10^{14}$ W/cm$^2$ and 800 nm the
# ensemble collapses onto the mean field, and the $-25$ dB end of the plateau model is the last odd order below
# $N_c + 2.5\ln(10)\cdot\mathrm{fall}$, where the exponential tail has fallen by a factor $10^{2.5}$.

# %%
from ultrafastq.drivers import CoherentDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0 = intensity_wcm2_to_E0_au(1.0e14)
omega = wavelength_nm_to_omega_au(800.0)
plateau = ultrafastq_plateau.PlateauMedium(Ip=0.5, fall=2.0)
nc = plateau.cutoff(E0, omega)
end_closed = nc + 2.5 * np.log(10.0) * plateau.fall
out = run_experiment(CoherentDriver(), plateau, E0, omega, n_samples=8)
print(f"three-step cutoff N_c = {nc:.2f}; -25 dB point of the model {end_closed:.2f}; run_experiment end "
      f"H{out['cutoff']:.0f}; validity {out['validity']['status']}")

# %% [markdown]
# The plugin's medium in a setup: the coherent drive at $10^{14}$ W/cm$^2$ and 800 nm on the `PlateauMedium`, drawn
# with the plugin's own card, which its `register()` registered (`viz.register_spec` in `register_drawing()`): its
# glyph, a gas jet, its fields $I_p = 0.5$ (atomic units, as `response` takes them: 13.6 eV) and `fall = 2`, marked
# default because they equal the plugin's defaults, and its run-time methods `cutoff` and `response`, listed and never
# called. Before the template drew its card, the visual layer drew the medium through the medium protocol's generic
# card. It is this notebook's first figure: the medium exists from section 3 on.

# %%
plateau_setup = viz.setup(CoherentDriver(), plateau, run=dict(mean_E0=E0, omega=omega))
plateau_setup

# %% [markdown]
# The run as `viz.draw` shows a result, its strip from the setup above (`viz.setup_of` would draw the plugin's
# medium as a placeholder: the library rebuilds only its own classes from a description). The knee is the three-step
# cutoff $N_c$ = H21.0, the $-25$ dB end H31; the badge reads "exact": a coherent drive's ensemble is its mean
# field.

# %%
viz.draw(out, setup=plateau_setup)

# %% [markdown]
# Recipes build their driver and medium from the class registered under the name they give, with the recipe's
# arguments (notebook 0.13): the plugin's medium by the name its `register()` gave, the library's drivers and media by
# the names `register_builtin_plugins()` gives them.

# %%
from ultrafastq.recipes import run_recipe

plugins.register_builtin_plugins()
recipe = {"driver": {"type": "CoherentDriver"},
          "medium": {"type": "ultrafastq_plateau.PlateauMedium", "args": {"Ip": 0.5, "fall": 2.0}},
          "intensity_wcm2": 1.0e14, "wavelength_nm": 800, "n_samples": 8}
from_recipe = run_recipe(recipe)
print(f"recipe {from_recipe['provenance']['recipe_hash'][:16]}...: end H{from_recipe['cutoff']:.0f}, spectrum identical "
      f"to the direct run: {np.array_equal(from_recipe['spectrum'], out['spectrum'])}")

# %% [markdown]
# ## 6. What the harness and the registry refuse
#
# A medium with two mistakes (a spectrum that goes negative and an ionization fraction above one) and a manifest with
# two (another major version of the API, and no evidence named): the report names each failure. `register_plugin`
# refuses an object that lacks the protocol's members. A refusal of the plugin is not a mistake: a medium of another
# regime that raises `ValueError` (or a refusal of the capability layer) at the harness's probe point, 800 nm at about
# $3\times10^{13}$ W/cm², passes with the reason recorded, and names a point of its own regime in `contract_probe` to
# have its behaviour checked there.

# %%
class LeakyMedium:
    """A medium with two mistakes."""

    name = "leaky"

    def response(self, E0, omega, **kwargs):
        h = np.arange(1.0, 40.0, 2.0)
        return {"harmonics": h, "spectrum": np.cos(h) * E0**2, "amplitude": None, "ionization_fraction": 1.5}


bad = plugins.contract_check(LeakyMedium(), manifest={"name": "leaky", "api": "2.0", "kind": "medium"})
print(plugins.contract_text(bad))
try:
    plugins.register_plugin("medium", "nothing", object())
except TypeError as exc:
    print("register_plugin refused:", exc)


class MidInfraredMedium:
    """A medium of another regime: defined for wavelengths above 1.5 um only."""

    name = "mid-infrared"

    def response(self, E0, omega, **kwargs):
        if omega > 0.03:
            raise ValueError("defined for wavelengths above 1.5 um")
        h = np.arange(1.0, 40.0, 2.0)
        return {"harmonics": h, "spectrum": np.exp(-h / 10.0) * E0**2, "amplitude": None, "ionization_fraction": 0.0}


refused = plugins.contract_check(MidInfraredMedium(), "medium", evidence=False)
print(plugins.contract_text(refused))
MidInfraredMedium.contract_probe = {"E0": 0.01, "omega": 0.02}         # a point of its regime, in atomic units
probed = plugins.contract_check(MidInfraredMedium(), "medium", evidence=False)
print(f"probed at its own point: {len(probed['contract'])} tests of its behaviour, contract passed: {probed['passed']}")

# %% [markdown]
# ## 7. The catalogue, discovery and citation
#
# `plugin_catalogue(evidence=True)` lists the registered plugins with their manifests, runs their evidence (the test
# file too, found near the plugin's module) and counts its evidence classes; an object registered under another kind
# than its manifest's (the plugin's validation record) is listed as part of the plugin. `discover_entry_points()` loads
# the plugins installed under the entry-point group `ultrafastq.plugins`; none is installed in this environment. Every
# registration is noted for `uq.cite()`.

# %%
rows = [row for row in plugins.plugin_catalogue(evidence=True) if row["manifest"] is not None]
for row in rows:
    extra = (f"part of {row['part_of']}" if "part_of" in row else
             f"evidence classes {row['classes']}, evidence passed {row['evidence_passed']}")
    print(f"{row['kind']:9s} {row['name']:34s} level {row['manifest']['level']}: {extra}")
print("installed plugins found by entry point:", plugins.discover_entry_points())
print("noted for citation:", citation.used()["plugin"])

# %% [markdown]
# ## Checks
#
# The fifteen kinds, the built-in medium's and driver's contracts passed without a manifest, the template's manifest
# (the same in the module and in `pyproject.toml`), the plugin's passed contract with its closed-form record and its
# test file run with its four tests passed, the end of the plateau model against its closed form and the recipe's
# identical rerun, the failures named for the broken medium, the registry's refusal, the refusal of a medium of
# another regime recorded as passed and its behaviour checked at the point it names, and the catalogue's evidence
# classes.

# %%
assert plugins.PLUGIN_API == "1.0" and len(plugins.PROTOCOLS) == 15
assert all(r["passed"] for rep in builtin_reports.values() for r in rep["contract"])
assert all(rep["passed"] and not rep["manifest_given"] and rep["manifest"] == [] for rep in builtin_reports.values())
assert plugins.check_plugin(object(), "medium")["missing"] == ["name", "response"]
assert refused["passed"] and len(refused["contract"]) == 1 and refused["contract"][0]["detail"].startswith("refused")
assert probed["passed"] and len(probed["contract"]) == 5
assert any(str(p).endswith("pyproject.toml") for p in written) and manifest.problems() == []
assert plugins.read_manifest(ultrafastq_plateau) == manifest and report["passed"]
assert {e["test"]: e["detail"] for e in report["evidence"]}["tests/test_plugin.py"] == "run with pytest: 4 passed"
assert out["cutoff"] == 2 * np.floor((end_closed - 1) / 2) + 1 and out["validity"]["status"] == "exact"
assert np.array_equal(from_recipe["spectrum"], out["spectrum"])
failed = {r["test"] for r in bad["contract"] if not r["passed"]}
assert not bad["passed"] and failed == {"spectrum finite and non-negative", "ionization fraction in [0, 1]"}
assert any("major version" in p for p in bad["manifest"]) and any(p.startswith("no evidence") for p in bad["manifest"])
plugin_row = next(row for row in rows if row["name"] == "ultrafastq_plateau.PlateauMedium")
assert plugin_row["evidence_passed"] and plugin_row["classes"] == {"CF": 1}
assert "medium/ultrafastq_plateau.PlateauMedium" in citation.used()["plugin"]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Plugin API 1.0: fifteen kinds in `PROTOCOLS`, their members from `protocol_members`, the library's own
#   implementations from `builtin_catalogue`.
# - `new_plugin` writes a complete plugin; `register_plugin` registers it (and refuses what lacks the protocol);
#   `contract_check` validates the manifest, the protocol, the kind's contract and the evidence, and judges an object
#   without a manifest by its protocol and contract.
# - A registered medium works in `run_experiment` and in recipes.
# - `plugin_catalogue` lists plugins with their evidence classes; `discover_entry_points` loads installed ones; `uq.cite`
#   credits them.
# - Next: plots and schematics (notebook 0.15). The model hierarchy a plugin declares its level in: notebook 0.10.
