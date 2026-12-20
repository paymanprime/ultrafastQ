# %% [markdown]
# The library has many models of the same physics, from closed forms and the strong-field approximation (SFA) to the
# time-dependent Schrödinger equation in three dimensions (3D TDSE), many-electron methods and independent codes. Two
# registries say which to use and why. The *model hierarchy* (`ultrafastq.hierarchy`) lists the levels with their
# approximations, the domain in which each is meant to be used, its parents and calibrations, and its measured
# accuracy, which comes from a *consistency matrix* of comparisons between levels and never from the level's own claims.
# The *capability registry* (`ultrafastq.capability`) records, for every engine, what it provides, what it requires,
# the regime in which it is valid and a cost model; its planner chooses the cheapest engine that serves a request and
# says why it rejected the others. The *router* (`ultrafastq.router.solve`) plans and runs in one call and stamps the
# result with its route.
#
# **You will learn**
# - how to read a level, and which levels apply to a situation (`hierarchy_report`);
# - what the consistency matrix holds, and how to read its statuses;
# - the capability registry: queries, the planner and its explanations, validity flags that bar a representation
#   from a target, and registering an engine of your own;
# - the routed entry point with its stamp, and its refusal outside the declared regime.
#
# Library modules used: `ultrafastq.hierarchy`, `ultrafastq.capability`, `ultrafastq.router`, `ultrafastq.sources`, `ultrafastq.viz`.

# %%
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import hierarchy
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The levels
#
# A `Level` names a model by its dotted path (resolved only on demand, so the registry imports no physics), its
# approximations, its domain (a test on a situation, with its statement in words), the levels it is checked against
# (`parents`), its validation records, the observables it provides, and a relative cost from 1 (cheapest) to 5. The
# level ids group by family: atoms, molecules, solids, few-mode quantum optics, macroscopic media, sources, ensembles,
# attosecond spectroscopy and the external (independent) codes.

# %%
levels = hierarchy.list_levels()
print(f"{len(levels)} levels:", dict(Counter(lid.split("/")[0] for lid in levels)))
for lid in ("atoms/sfa", "atoms/1d-softcore", "atoms/3d-sae", "ensemble/intensity", "fewmode/gaussian-multimode"):
    lv = hierarchy.get_level(lid)
    print(f"\n{lid} (cost {lv.cost}; model {lv.model})")
    print(f"  approximations: {', '.join(lv.approximations)}")
    print(f"  domain: {lv.domain_text[:150]}")
    print(f"  parents: {lv.parents}; provides: {', '.join(lv.observables[:4])}")
print("\nresolve() returns the model itself:", hierarchy.get_level("atoms/sfa").resolve())

# %% [markdown]
# The hierarchy in one figure: the 52 levels as a graph of their parent links, coloured by family, and below them
# the 96 cells of the consistency matrix (section 3) by their stored status. A stored table has no regime to check,
# so the badge reads "? validity unknown".

# %%
viz.mechanism(name="hierarchy_graph")

# %% [markdown]
# ## 2. Which levels apply
#
# `hierarchy_report` takes a situation (the hierarchy's own small `hierarchy.Scenario`: the system, species, $I_p$,
# wavelength, intensity, duration and, for jets, pressure and length) and the observables wanted, and returns every
# level with whether its domain applies, what it provides, its cost and the comparisons that measure its accuracy,
# plus the cheapest adequate level. For argon at 800 nm and $1.5\times10^{14}$ W/cm$^2$ (Keldysh parameter below 1)
# the SFA is adequate for a harmonic spectrum and its end; at $3\times10^{13}$ W/cm$^2$ the Keldysh parameter exceeds the
# SFA's domain.

# %%
cells = hierarchy.consistency_matrix()
for intensity in (1.5e14, 3e13):
    situation = hierarchy.Scenario(system="atom", species="Ar", ionization_potential=0.579, wavelength_nm=800.0,
                                   intensity_wcm2=intensity, n_cycles=8.0)
    rep = hierarchy.hierarchy_report(situation, ("spectrum", "end"), cells=cells)
    print(f"Ar, {intensity:.1e} W/cm^2: Keldysh {situation.keldysh:.2f}, cutoff order {situation.cutoff_order:.1f}")
    print(f"  recommended: {rep['recommended']}; adequate by cost: {rep['adequate']}")
    sfa = next(r for r in rep["levels"] if r["level"] == "atoms/sfa")
    print(f"  atoms/sfa applies: {sfa['applies']} ({sfa['domain']})")

# %% [markdown]
# ## 3. The consistency matrix
#
# Each `Cell` compares two adjacent levels on one observable at stated parameters: the difference, the tolerance
# where one is declared, and a status. *consistent* and *inconsistent* are judged against the tolerance;
# *documented* is a known difference recorded without one (the 1D atom's over-ionization, for instance); *pending*
# is a comparison that still needs a computation, with where it is scheduled. Every cell is carried by a check of
# the validation suite (`Cell.check`). The SFA's accuracy against the 3D TDSE is therefore a list of measured cells,
# and some of them are inconsistent: they mark where not to use the SFA. The lower panel of the opening figure draws
# the cells by status, each at the positions of its two levels.

# %%
status = Counter(c.status for c in cells)
print(f"{len(cells)} cells:", dict(status))
print("\ncells comparing the SFA with the 3D TDSE:")
for c in cells:
    if c.lower == "atoms/sfa" and c.higher == "atoms/3d-sae":
        tol = "no tolerance" if c.tolerance is None else f"tolerance {c.tolerance:g}"
        diff = "n/a" if c.difference is None else f"{c.difference:+.3g}"
        print(f"  {c.status:12s} {c.observable[:46]:46s} difference {diff:>9s} ({tol}); check {c.check}")

# %% [markdown]
# ## 4. The capability registry and its planner
#
# A `Capability` declares what an engine `provides` (targets such as `state:G`, the Gaussian state of a field), what
# it `requires` (installed extras, carriers, Markovian dynamics), its `regime` (bounds on named quantities), a cost
# model and flags. `query(target, available=..., **regime)` lists the engines that could serve a request; `plan`
# chooses the cheapest and records every rejection with its reason; `explain` prints it. Of engines with the same
# estimated cost the first registered is chosen, and the others are rejected as "as expensive". An engine is tested
# on the regime quantities the request states: those of the chosen engine that the request leaves out are listed in
# the route as not checked (`Route.unchecked`), and `strict=True` leaves such engines out of a plan or a query.

# %%
from ultrafastq.capability import CAPABILITIES, Capability, CostModel, Request, UnsupportedCapability, explain, plan, query

print(f"{len(CAPABILITIES)} engines registered")
print("state:G from a kernel, n_emitted = 1e-4:",
      [c.engine for c in query("state:G", available={"carrier:frequency"}, n_emitted=1e-4)])
route = plan(Request("state:G", {"n_emitted": 1e-4}, frozenset({"carrier:frequency"}), {"n": 200}))
print(explain(route))
loose = plan(Request("state:G", {}, frozenset({"carrier:frequency"}), {"n": 200}))
print(f"\nwithout a stated n_emitted the plan of {loose.engine} says what it did not check: {loose.unchecked}")

# %% [markdown]
# Flags carry what a representation must not be used for. The positive-$P$ sampler returns numbers for squeezing and
# sub-Poissonian statistics, but they are wrong (Gothelf, Madsen and Lange; Mao and He), so its capability carries
# `no_squeezing_claims` and `no_sub_poissonian_claims` and the planner bars it from those targets, while it still serves
# mean photon numbers. With no other engine offering $g^{(2)}$ from samples, the request is refused with the reason.

# %%
print(explain(plan(Request("mean_photons", {}, frozenset(), {"n": 100}))))
for target in ("g2", "squeezing_coefficient"):
    try:
        plan(Request(target, {}, frozenset(), {"n": 100}))
    except UnsupportedCapability as exc:
        print(f"\nrefused {target!r}:", str(exc).split("rejected: ")[1][:170])

# %% [markdown]
# An engine of your own enters the same way: a `Capability` registered with `register_capability`. Here a
# hypothetical closed-form engine for $g^{(2)}$ of Gaussian states, valid for any photon number, makes the request
# plannable; the positive-$P$ route is still barred, and the explanation says so.

# %%
from ultrafastq.capability import register_capability

mine = Capability("my_package.gaussian_g2", frozenset({"g2"}), frozenset(), {"nbar": (0.0, float("inf"))},
                  CostModel("1", 0.0), provenance="derived", flags=("closed_form",))
register_capability(mine, replace=True)
g2_route = plan(Request("g2", {"nbar": 3.0}, frozenset(), {"n": 100}))
print(explain(g2_route))

# %% [markdown]
# ## 5. The routed entry point
#
# `router.solve(target, source)` plans over the engine that computes the value: the source itself for its cumulants,
# its Gaussian state (`state:G`) and the observables of that state (squeezing, $g^{(2)}$, ...), or the exact joint
# engine the source names for its matter-field state (`state:H`). It evaluates the source's emitted photon number
# itself on every call, whatever else `params` states, and plans strictly: an engine whose regime names a quantity
# that is neither evaluated nor stated is refused, so every value it returns lies inside the declared regime of the
# engine that computed it. It runs the route and stamps the result with that engine (`engine`, and the source's own as
# `source`), its flags, its rejections, its provenance and the conventions of the value. An *emission source* (the
# driven two-level emitter of the identity registry, `sources.two_level_source`) declares that its cumulant ladder is
# valid while the emitted photon number stays below $3\times10^{-3}$. Within the regime the router returns the third
# connected cumulant $\kappa_3$ of the emitted field. A stronger coupling that emits more is refused for the third
# cumulant, the Gaussian state and its squeezing alike, with the regime value that failed; its exact joint state has
# no such limit and comes from the exact engine.

# %%
from ultrafastq.router import solve
from ultrafastq.sources import two_level_source

weak = two_level_source(g=0.0025, pts_per_cycle=120)
print("source capability:", weak.capability().engine, "| regime", weak.capability().regime,
      "| provides", sorted(weak.capability().provides))
res = solve("third_cumulant", weak)
print(f"kappa_3 = {res.value:.4e}; route {res.route.engine}, flags {res.route.flags}; "
      f"conventions stamped {res.provenance['conventions']}")
strong = two_level_source(g=0.02, pts_per_cycle=120)
refused = {}
for target in ("third_cumulant", "state:G", "squeezing_coefficient"):
    try:
        solve(target, strong)
    except UnsupportedCapability as exc:
        refused[target] = str(exc).split("rejected: ")[1]
        print(f"refused {target!r} (g = 0.02):", refused[target])
exact = solve("state:H", strong, n_fock=24)
print(f"state:H (g = 0.02): a {type(exact.value).__name__} from {exact.route.engine} (source {exact.provenance['source']})")

# %% [markdown]
# The same third cumulant from the source's own cumulant ladder (`cumulants(3).third(0)`) is the value the route
# produced: the stamp names the engine that ran.

# %%
direct = weak.cumulants(3).third(0)
print(f"direct ladder: {direct:.4e}; difference {abs(direct - res.value):.1e}")

# %% [markdown]
# ## Checks
#
# The registry's contents, the recommended level and the SFA's domain at the two intensities, the statuses of the
# matrix, the planner's choice, its ties and its bars, the user-registered engine, and the routed values: the stamp
# and its conventions, the refusals out of regime, and the exact joint state from the exact engine.

# %%
assert len(levels) > 40 and "atoms/sfa" in levels and hierarchy.get_level("atoms/sfa").resolve().__name__ == "GasJet"
rep_hi = hierarchy.hierarchy_report(hierarchy.Scenario(system="atom", species="Ar", ionization_potential=0.579,
                                                       intensity_wcm2=1.5e14), ("spectrum", "end"), cells=cells)
rep_lo = hierarchy.hierarchy_report(hierarchy.Scenario(system="atom", species="Ar", ionization_potential=0.579,
                                                       intensity_wcm2=3e13), ("spectrum", "end"), cells=cells)
assert next(r["applies"] for r in rep_hi["levels"] if r["level"] == "atoms/sfa")
assert not next(r["applies"] for r in rep_lo["levels"] if r["level"] == "atoms/sfa")
assert set(status) <= {"consistent", "inconsistent", "documented", "pending"} and status["consistent"] > status["inconsistent"] > 0
assert all(c.check for c in cells)
assert route.engine in {c.engine for c in query("state:G", available={"carrier:frequency"}, n_emitted=1e-4)}
assert g2_route.engine == "my_package.gaussian_g2"
assert any(eng == "representations.positive_p_route" and "no_sub_poissonian_claims" in why for eng, why in g2_route.rejected)
assert any(why.startswith("as expensive") for _, why in route.rejected)
assert route.unchecked == () and loose.unchecked == ("regime: n_emitted",)
assert res.route.engine == res.provenance["engine"] == "sources.two_level" and abs(direct - res.value) < 1e-15
assert res.provenance["conventions"]["vacuum_variance"] == 0.5
assert set(refused) == {"third_cumulant", "state:G", "squeezing_coefficient"} and all("regime" in r for r in refused.values())
assert exact.route.engine == "hybrid.TwoLevelEmitterSource" and type(exact.value).__name__ == "HybridState"
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `hierarchy.list_levels`, `get_level` and `hierarchy_report` say which models exist, where they apply and which is
#   the cheapest adequate one; `consistency_matrix` holds their measured accuracy, cell by cell, each carried by a check.
# - `capability.query`, `plan` and `explain` choose an engine by target, requirements, regime and cost, with every
#   rejection explained; flags bar representations from targets they get wrong; `register_capability` adds an engine.
# - `router.solve` plans over the engine that computes the value, runs it, stamps it, and refuses a source outside its
#   declared regime, or whose regime it cannot check, for every target that rests on that regime.
# - Next: the two general cores, the ensemble and the hybrid matter-field state (notebook 0.11). The levels in action:
#   chapter 10 ([Atoms and molecules](../10_atoms_and_molecules/README.md)).
