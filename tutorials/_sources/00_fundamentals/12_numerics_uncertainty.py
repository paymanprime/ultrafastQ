# %% [markdown]
# Every number of a simulation depends on numerical choices: a time step, a grid, a Fock cutoff, a number of nodes or
# samples. ultrafastQ treats them as part of the result. `ultrafastq.numerics` provides the services every engine
# shares (grid sizing and Nyquist guards, refinement drivers that return their whole history and never hide a failure,
# truncation guards, one quadrature rule, propagators with error estimates), and `ultrafastq.uq` the objects that carry
# what is known about a number: contributions of named kinds, budgets that combine only what may be combined,
# convergence certificates, and a guard that refuses an uncertified value where a certified one is required.
#
# **You will learn**
# - how a time grid and an ensemble limit a spectrum's end, how the guards say so, why an end is read against a band
#   fixed in harmonic orders, and an end with an interval;
# - refinement with `refine`, a convergence failure with its history, and Richardson extrapolation;
# - the truncation, physicality and budget guards;
# - the shared Magnus propagators and their observed order, and an adaptive step;
# - uncertainty contributions and budgets, convergence certificates, `require_certified`, and error propagation.
#
# Library modules used: `ultrafastq.numerics`, `ultrafastq.uq`, `ultrafastq.experiment`, `ultrafastq.ensembles`,
# `ultrafastq.semiclassical`, `ultrafastq.capability`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import numerics
from ultrafastq.capability import BudgetExceeded, ConvergenceFailure
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Grids and Nyquist guards
#
# A time grid of step $\Delta t$ represents frequencies up to the Nyquist frequency $\pi/\Delta t$: a harmonic spectrum
# computed on $p$ points per optical cycle ends at the order $p/2$. `size_for(omega_max, t_total)` gives the number of
# samples that puts a frequency below 80 % of the Nyquist frequency, and `nyquist_report(grid, omega_max)` checks a
# grid. Single-mode BSV pushes the end of a hydrogen spectrum at $1.5\times10^{14}$ W/cm$^2$ beyond H70 (notebook 0.8
# and below). Resolving the spectrum a little beyond its end, to H85, needs $2\times85/0.8 \approx 213$ points per
# cycle: the default 220 is enough, 130 is not.

# %%
omega = 0.0569542                                    # 800 nm
T8 = 8 * 2 * np.pi / omega
need = numerics.size_for(85 * omega, T8)
print(f"H85 over 8 cycles needs {need} samples ({(need - 1) / 8:.1f} per cycle)")
nyq = {}
for ppc in (130, 220, 300):
    rep = numerics.nyquist_report(np.linspace(0.0, T8, 8 * ppc + 1), 85 * omega)
    nyq[ppc] = rep.ok
    print(f"{ppc:4d} points per cycle: Nyquist order {rep.nyquist / omega:6.1f}, H85 within 80 % of it: {rep.ok}")
mem = numerics.resolution_report(20.0, np.linspace(0.0, T8, 8 * 130 + 1), name="a 20 a.u. correlation time")
print(f"{mem.name}: {mem.samples_per_scale:.1f} samples per scale, resolved {mem.resolved}")

# %% [markdown]
# The ensemble end depends on the time grid and on the ensemble. Too coarse a grid cuts the spectrum: at 130 points
# per cycle the axis stops at H65, and the "$-25$ dB end" that `run_experiment` returns is the end of the axis,
# which its `cutoff_at_range_end` flags. `semiclassical.sfa.measured_end` measures the end 25 dB below the plateau
# (here between H11 and the three-step cutoff $N_c = (I_p + 3.17\,U_p)/\omega$ = H27.1) and flags an end at the top
# of the computed range as `capped`.

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import ensemble_convergence, run_experiment
from ultrafastq.media import GasJet
from ultrafastq.semiclassical.sfa import measured_end

E0 = np.sqrt(1.5e14 / 3.50944758e16)
bsv, hydrogen = BSVDriver(n_modes=1), GasJet(Ip=0.5)
band = (11.0, (0.5 + 3.17 * E0**2 / (4 * omega**2)) / omega)
coarse = run_experiment(bsv, hydrogen, E0, omega, n_samples=16, pts_per_cycle=130)
m_coarse = measured_end(coarse["harmonics"], coarse["spectrum"], plateau_band=band)
print(f"130 points per cycle: axis ends at H{coarse['harmonics'].max():.1f}, run_experiment's end H{coarse['cutoff']:.1f}; "
      f"measured_end: {m_coarse.status} ({m_coarse.reason})")

# %% [markdown]
# The runs of this section as a setup: single-mode bright squeezed vacuum at $1.5\times10^{14}$ W/cm$^2$ and 800 nm
# on a gas jet of hydrogen ($I_p = 0.5$ a.u., the jet's default).

# %%
viz.setup(bsv, hydrogen, run=dict(mean_E0=E0, omega=omega))

# %% [markdown]
# The coarse run as `viz.draw` shows a result: its time grid (`pts_per_cycle = 130`) is printed under it, and its
# spectrum stops with the axis at H65, before the ensemble's fall-off reaches −25 dB: the view marks no knee or end
# for the ensemble and notes that the range cuts it. The badge reads "outside validity" (✕): the average of squeezed
# light over its Husimi function holds in the bright limit, but the strongest node reaches 5.1 times hydrogen's
# barrier-suppression intensity, where the strong-field approximation fails.

# %%
viz.draw(coarse)

# %% [markdown]
# `experiment.ensemble_convergence` reruns an ensemble over node counts (at 200 points per cycle) and over time grids
# (at the largest node count), and returns the history of the plateau yield, the plateau knee and the $-25$ dB end,
# with a verdict per knob: converged when the last change of the yield is within 10 % and those of both cutoffs, the
# knee and the end, within two orders (its `tol`). It reads the end in two ways: `drop`, the end that `run_experiment`
# returns, and `end`, read by `measured_end` against one band fixed in harmonic orders for every run (`end_band`, by
# default H11 to $N_c$), with its status. The node verdict reads `drop`, which at one grid is the same reading for
# every node count; the grid verdict reads `end`, and needs it measured (`ok`) on both grids. With the default
# stratified nodes the nodes have not converged: as nodes are added the knee moves by 20 orders and the end by 7 to 8,
# because the far tail of the single-mode BSV law is carried by a few nodes. The grid has converged.

# %%
conv = ensemble_convergence(bsv, hydrogen, E0, omega, n_samples_list=(8, 16, 32), pts_per_cycle_list=(220, 300))
print(f"end band: H{conv['end_band'][0]:.0f} to H{conv['end_band'][1]:.1f}")
for n, row in conv["nodes"].items():
    print(f"{n:3d} nodes, 200 points per cycle: drop H{row['drop']:.1f}, end H{row['end']:.1f} ({row['end_status']}), "
          f"plateau knee H{row['knee']:.1f}")
for ppc, row in conv["grid"].items():
    print(f"{ppc:3d} points per cycle, 32 nodes: drop H{row['drop']:.1f}, end H{row['end']:.1f} ({row['end_status']}), "
          f"plateau knee H{row['knee']:.1f}")
for knob in ("node_changes", "grid_changes"):
    last = conv[knob][-1]
    print(f"last {knob.replace('_', ' ')}: yield {100 * last['yield_rel']:.2f} %, knee {last['knee_abs']:.1f} orders, "
          f"drop {last['drop_abs']:.1f} orders, end {last['end_abs']:.2f} orders")
print("converged:", conv["converged"])

# %% [markdown]
# The 16-node ensemble on the full grid (220 points per cycle, 8 cycles), which covers every node's cutoff: the
# stratified nodes on the single-mode law, the SFA spectrum of each node and their weighted mean. The strongest
# nodes carry the end. The badge reads "outside validity": the top node lies 5.1 times above hydrogen's
# barrier-suppression intensity, beyond the undepleted SFA of each node.

# %%
viz.mechanism(bsv, "intensity_ensemble", mean_E0=E0, omega=omega, Ip=0.5, n_nodes=16, n_cycles=8,
              pts_per_cycle=220)

# %% [markdown]
# Why the grid verdict reads the end against a fixed band: `drop` takes its plateau level over the lower half of the
# computed range, and a finer grid extends that range into the fall-off of the spectrum (to H110 at 220 points per
# cycle, H150 at 300), so the level drops and `drop` moves out by 4.6 orders. The spectra themselves agree within a
# fraction of a dB, as the two runs below show, and the end against the fixed band stays at H69.0: a verdict on `drop`
# would judge the reading, not the spectrum.

# %%
grids = {ppc: run_experiment(bsv, hydrogen, E0, omega, n_samples=32, pts_per_cycle=ppc) for ppc in (220, 300)}
for ppc, out in grids.items():
    print(f"{ppc} points per cycle: axis to H{out['harmonics'].max():.0f}, run_experiment's end (drop) H{out['cutoff']:.1f}")
(h220, s220), (h300, s300) = ((out["harmonics"], out["spectrum"]) for out in grids.values())
on = (h220 > 1) & (h220 < 80)
spread_db = np.abs(10 * np.log10(np.interp(h220[on], h300, s300) / s220[on])).max()
print(f"largest difference of the two spectra from H1 to H80: {spread_db:.2f} dB")

# %% [markdown]
# For the nodes the remedy is an unbiased estimator with an interval: shots drawn by importance sampling of the
# intensity law and weighted (`estimator="importance"`), with bootstrap replicas of the ensemble spectrum over the shots.
# `ensembles.estimators.end_with_uncertainty` reads the end with `measured_end` and its central 68 % interval from the
# replicas. The ends from 64 and 128 shots agree within their intervals of about two orders: this end can be quoted,
# with its interval. The question `ensemble_cutoff` (chapter 2, [Quantum high-harmonic
# generation](../02_quantum_hhg/README.md)) does the same, raises the time grid while the end is capped, and certifies
# the end over seeds and grids.

# %%
from ultrafastq.ensembles.estimators import end_with_uncertainty

unbiased = {}
for shots in (64, 128):
    out = run_experiment(bsv, hydrogen, E0, omega, n_samples=shots, estimator="importance", rng=np.random.default_rng(0))
    unbiased[shots] = end_with_uncertainty(out["harmonics"], out["spectrum"], out["estimate"]["replicas"], plateau_band=band)
    end, (lo, hi), status = unbiased[shots]
    print(f"{shots:4d} importance shots: end H{end:.1f}, 68 % interval H{lo:.1f} to H{hi:.1f}, status {status}, "
          f"effective sample size {out['estimate']['ess']:.0f}")

# %% [markdown]
# ## 2. Refinement drivers that return their history
#
# `refine(fn, knob, values, tol)` evaluates a quantity along a schedule of a numerical knob until two successive
# values agree within a relative tolerance, and returns a `ConvergenceReport`: the knob, the full history, whether it
# converged, the final value and the last change. If the schedule runs out it says `converged=False`, and with
# `raise_on_failure=True` it raises `ConvergenceFailure` carrying the history. For a scheme of known order,
# `richardson` extrapolates the last two values. Here: the trapezoid rule for $\int_0^\pi \sin t\,dt = 2$, whose error
# falls as $h^2$ with the step $h$; a relative tolerance of $10^{-3}$ is reached at 65 points, $10^{-6}$ is not reached
# by 17 points.

# %%
from ultrafastq.numerics import quadrature


def trapezoid_sin(n):
    t = np.linspace(0.0, np.pi, int(n))
    return float(np.real(quadrature.integrate(np.sin(t), t)))


ref = numerics.refine(trapezoid_sin, "points", [5, 9, 17, 33, 65, 129], 1e-3)
print(f"converged {ref.converged} at {int(ref.history[-1][0])} points; history {[(int(n), round(v, 6)) for n, v in ref.history]}; "
      f"last change {ref.change:.1e}")
extrap = numerics.richardson(ref.history[-2][1], ref.history[-1][1], ratio=2, order=2)
print(f"Richardson from the last two values: {extrap:.9f} (exact 2)")
try:
    numerics.refine(trapezoid_sin, "points", [5, 9, 17], 1e-6, raise_on_failure=True)
except ConvergenceFailure as exc:
    print(f"ConvergenceFailure: {exc}; history carried: {len(exc.history)} entries")

# %% [markdown]
# ## 3. Truncation, physicality and budget guards
#
# - `fock_guard(populations, tol)` takes the evidence of a Fock truncation from the population of the highest
#   retained level (the norm cannot reveal it: a unitary evolution keeps the norm).
# - `rank_guard(weights, rank)` reports the Schmidt weight discarded beyond a rank.
# - `component_guard(n, budget)` refuses more components than a `Budget` allows.
# - `minimal_noise(cov, budget=...)` repairs a covariance that violates $\sigma + i\Omega/2 \succeq 0$ by the smallest
#   isotropic noise and reports the amount; beyond the budget the moments are inconsistent and it refuses.

# %%
from ultrafastq.capability import Budget
from ultrafastq.states import coherent_pn

for cut in (20, 40):
    g = numerics.fock_guard(coherent_pn(3.0, cut))
    print(f"coherent |alpha| = 3 at n_max = {cut}: top population {g.residual:.1e}, ok {g.ok}")
rg = numerics.rank_guard(np.array([0.6, 0.3, 0.09, 0.01]), 2)
print(f"rank guard, Schmidt weights (0.6, 0.3, 0.09, 0.01) cut at rank 2: discarded weight {rg.residual:.2f}, ok {rg.ok}")
try:
    numerics.component_guard(5000, Budget(components=1024))
except BudgetExceeded as exc:
    print("component guard refused:", exc)
slightly_off = np.array([[0.49, 0.0], [0.0, 0.5]])         # a fitted covariance just below the uncertainty bound
repaired, rr = numerics.minimal_noise(slightly_off)
print(f"physicality margin {numerics.physicality_margin(slightly_off):+.5f} -> repaired with added noise "
      f"{rr.added_noise:.5f}; margin after {rr.min_eigenvalue_after:+.1e}")
try:
    numerics.minimal_noise(np.array([[0.2, 0.0], [0.0, 0.5]]))
except BudgetExceeded as exc:
    print("refused:", exc)

# %% [markdown]
# ## 4. Propagators with their order and their error
#
# `numerics.propagators` holds the propagators of $i\,\partial_t\psi = H(t)\psi$ that the engines share. A
# `FieldHamiltonian` is $H(t) = H_0 + \sum_i f_i(t)V_i$ given by matrix-vector products; `propagate` steps it with the
# exponential midpoint rule (order 2) or the commutator-free Magnus integrators CFM4 and CFM6 (orders 4 and 6), each
# exponential by Lanczos with an a-posteriori error bound. `convergence_order` measures the order a scheme achieves
# against a fine reference: the check every scheme passes. The test system is a two-level atom driven at its
# resonance, $H = \sigma_z/2 + 0.4\cos(t)\,\sigma_x$, with time in units of the inverse transition frequency.

# %%
sz = np.diag([1.0, -1.0]).astype(complex)
sx = np.array([[0.0, 1.0], [1.0, 0.0]], complex)
H = numerics.FieldHamiltonian(lambda v: 0.5 * sz @ v, [lambda v: sx @ v], [lambda t: 0.4 * np.cos(t)])
psi0 = np.array([0.0, 1.0], complex)
orders = {}
fig, ax = plt.subplots()
for scheme, steps in (("midpoint", [25, 50, 100, 200]), ("cfm4", [25, 50, 100, 200]), ("cfm6", [10, 20, 40, 80])):
    co = numerics.convergence_order(H, psi0, 0.0, 20.0, scheme, steps)
    orders[scheme] = co["orders"]
    ax.loglog(20.0 / np.array(steps), co["errors"], "o-",
              label=f"{scheme}: observed orders " + ", ".join(f"{o:.2f}" for o in co["orders"]))
ax.set(xlabel=r"time step $\Delta t$ (units of $1/\omega_0$)", ylabel="error of the final state",
       title="Magnus propagators on a driven two-level atom")
ax.legend(fontsize=7)
fig.tight_layout()

out = numerics.propagate(H, psi0, np.linspace(0.0, 20.0, 201), "cfm4")
pop = np.abs(out["psi"]) ** 2
print(f"CFM4, 200 steps: populations ({pop[0]:.6f}, {pop[1]:.6f}), summed Krylov error bound "
      f"{out['krylov_error_bound']:.1e}, {out['matvecs']} matrix-vector products")

# %% [markdown]
# `adaptive_propagate` chooses the step by step doubling (one step against two half steps), accepts a step when the
# local error estimate is below the tolerance, and returns the steps, the rejections and the summed estimate.

# %%
ad = numerics.adaptive_propagate(H, psi0, 0.0, 10.0, tol=1e-6)
fine = numerics.propagate(H, psi0, np.linspace(0.0, 10.0, 2001), "cfm6")["psi"]
print(f"adaptive CFM4 to t = 10: {len(ad['steps'])} steps from {ad['steps'].min():.3f} to {ad['steps'].max():.3f}, "
      f"{ad['rejected']} rejected; error estimate {ad['error_estimate']:.1e}, error against a fine CFM6 run "
      f"{np.linalg.norm(ad['psi'] - fine):.1e}")

# %% [markdown]
# ## 5. Uncertainty contributions and budgets
#
# A `uq.Contribution` is one named source of uncertainty with an interval and a kind: *statistical* (sampling),
# *numerical* (grid, step, truncation), *model* (a choice between models), *definition* (a measure or threshold) or
# *detector* (a calibration). A `Budget` combines the statistical, numerical and detector ones, in quadrature
# (independent) or linearly (worst case). Model and definition contributions are choices, not errors, so it reports
# them as separate ranges and never adds them in. A kind outside these five is refused. `budget_table` renders budgets
# for a paper. The numbers below are an illustration of a budget for an ensemble end (in harmonic orders); it has no
# detector contribution, so its combined error comes from the statistical and numerical ones.

# %%
from ultrafastq import uq as unc

end_budget = unc.Budget((unc.Contribution.symmetric("Monte Carlo of the shots", "statistical", 0.6),
                         unc.Contribution("time grid (last change)", "numerical", 0.0, 1.8),
                         unc.Contribution("rate model, ADK against PPT", "model", 2.0, 0.5),
                         unc.Contribution("-25 dB against -30 dB end", "definition", 0.0, 3.0)))
print("combined (statistical + numerical), quadrature:", tuple(round(x, 3) for x in end_budget.total("quadrature")),
      "| linear:", end_budget.total("linear"))
print("ranges kept apart:", end_budget.ranges())
print("dominant:", end_budget.dominant().name)

# %% [markdown]
# ## 6. Convergence certificates
#
# `uq.converge(f, parameter, schedule, tolerance)` runs a quantity along a schedule and returns the value at the last
# setting with a `Certificate`: the schedule tried, the values, the tolerance, and whether the last two agree.
# (`uq.certify` does the same for any computation, given a function that reads the scalar to watch from its result.) A
# `UncertainValue` carries a value with its budget and certificates; `require_certified` refuses one that is not
# certified, as the library's own number generator does for manuscript values.
#
# Two ensembles of the single-mode BSV intensity law (notebook 0.11) make the point: the third moment
# $\langle I^3\rangle/\langle I\rangle^3$ (exactly 15) is certified by Gauss-gamma nodes at once, while stratified nodes do
# not converge on this heavy tail within the schedule, and the guard refuses that value.

# %%
from ultrafastq import ensembles
from ultrafastq.states import intensity_distribution

I_grid, P_grid = intensity_distribution("bsv", 1.0, n_modes=1, n_points=4000)
schedule = [8, 16, 32, 64]
gamma_value, gamma_cert = unc.converge(
    lambda n: ensembles.gauss_gamma_nodes(0.5, 1.0, int(n)).average(lambda m: m["intensity"] ** 3), "nodes", schedule, 1e-3,
    relative=True)
strat_value, strat_cert = unc.converge(
    lambda n: ensembles.stratified_nodes(I_grid, P_grid, int(n), key="intensity").average(lambda m: m["intensity"] ** 3),
    "nodes", schedule, 1e-3, relative=True)
for label, value, cert in (("Gauss-gamma", gamma_value, gamma_cert), ("stratified", strat_value, strat_cert)):
    print(f"{label:11s}: <I^3> = {value:8.4f}; schedule {list(cert.schedule)} -> {[round(v, 3) for v in cert.observable]}, "
          f"converged {cert.converged}")

certified = unc.UncertainValue(gamma_value, unc.Budget((unc.Contribution.symmetric("nodes", "numerical", gamma_cert.last_change),)),
                               (gamma_cert,), "<I^3>, Gauss-gamma")
uncertified = unc.UncertainValue(strat_value, unc.Budget((unc.Contribution.symmetric("nodes", "numerical", strat_cert.last_change),)),
                                 (strat_cert,), "<I^3>, stratified")
print(certified, "| certified:", certified.certified)
try:
    unc.require_certified(uncertified)
except unc.UncertifiedValueError as exc:
    print("require_certified refused:", exc)
print(unc.budget_table([("<I^3> (Gauss-gamma)", certified), ("ensemble end (illustrative)", unc.UncertainValue(71.0, end_budget))]))

# %% [markdown]
# ## 7. Propagating uncertainties
#
# Arithmetic on uncertain values is not overloaded: propagation is explicit, so that correlations are never dropped
# silently. `propagate_linear(f, x, cov)` is first order, $\sigma_f^2 = J C J^{\mathsf T}$ with the Jacobian from central
# differences; `propagate_sampling(f, sampler, n)` draws the inputs and reports the mean and a central interval, for
# nonlinear functions. The ponderomotive energy $U_p = E_0^2/4\omega^2 \propto I\lambda^2$ with a 5 % uncertain intensity
# and a 1 % uncertain wavelength has, to first order, a relative error $\sqrt{0.05^2 + (2\times0.01)^2} = 5.39\,\%$.

# %%
def Up_eV(x):
    intensity, wavelength = x
    E = np.sqrt(intensity / 3.50944758e16)
    w = 45.5633525 / wavelength
    return E**2 / (4 * w**2) * 27.211386


x0 = np.array([1.5e14, 800.0])
cov = np.diag([(0.05 * x0[0]) ** 2, (0.01 * x0[1]) ** 2])
lin = unc.propagate_linear(Up_eV, x0, cov, name="Up (first order)")
smp = unc.propagate_sampling(lambda x: Up_eV(x), lambda rng: rng.multivariate_normal(x0, cov), n=4000,
                             rng=np.random.default_rng(1), name="Up (sampled)")
print(f"first order: {lin}  relative {lin.error / lin.value:.4f} (closed form {np.hypot(0.05, 0.02):.4f})")
print(f"sampled:     {smp}")

# %% [markdown]
# ## Checks
#
# The Nyquist arithmetic, the capped end at 130 points per cycle, the verdicts of `ensemble_convergence` (the nodes
# unconverged in knee and end; the grid converged, its end against the fixed band steady while `drop` moves), the two
# spectra within a fraction of a dB, the unbiased ends at 64 and 128 shots within each other's intervals, the
# refinement and Richardson's value, the guards (the repair adds exactly the missing eigenvalue), the observed orders
# 2, 4 and 6, the adaptive step's accuracy, the budget arithmetic, the certificates and the refusal, and the propagated
# error against its closed form.

# %%
assert abs((need - 1) / 8 - 2 * 85 / 0.8) < 1 and nyq == {130: False, 220: True, 300: True}
assert m_coarse.status == "capped" and coarse["harmonics"].max() - coarse["cutoff"] < 1.0
assert conv["converged"] == {"nodes": False, "grid": True} and abs(conv["end_band"][1] - band[1]) < 1e-9
node_last, grid_last = conv["node_changes"][-1], conv["grid_changes"][-1]
assert node_last["knee_abs"] > 2 and node_last["drop_abs"] > 2 and node_last["end_abs"] > 2
assert grid_last["drop_abs"] > 2 and grid_last["end_abs"] < 0.1 and all(r["end_status"] == "ok" for r in conv["grid"].values())
assert all(abs(grids[ppc]["cutoff"] - conv["grid"][ppc]["drop"]) < 1e-9 for ppc in (220, 300)) and spread_db < 0.5
(e64, (l64, h64), s64), (e128, (l128, h128), s128) = unbiased[64], unbiased[128]
assert s64 == s128 == "ok" and l64 <= e128 <= h64 and l128 <= e64 <= h128 and band[1] < l128
assert ref.converged and int(ref.history[-1][0]) == 65 and abs(extrap - 2.0) < 1e-6
assert not numerics.fock_guard(coherent_pn(3.0, 20)).ok and numerics.fock_guard(coherent_pn(3.0, 40)).ok
assert rr.restored and abs(rr.added_noise + numerics.physicality_margin(slightly_off)) < 1e-9 and rr.min_eigenvalue_after > -1e-12
assert all(abs(o - 2) < 0.05 for o in orders["midpoint"]) and all(abs(o - 4) < 0.05 for o in orders["cfm4"])
assert all(abs(o - 6) < 0.6 for o in orders["cfm6"])
assert np.linalg.norm(ad["psi"] - fine) < 1e-5
lo, hi = end_budget.total("quadrature")
assert abs(lo - 0.6) < 1e-12 and abs(hi - np.hypot(0.6, 1.8)) < 1e-12 and set(end_budget.ranges()) == {"rate model, ADK against PPT", "-25 dB against -30 dB end"}
assert gamma_cert.converged and abs(gamma_value - 15) < 1e-9 and not strat_cert.converged and strat_value < 15
assert certified.certified and not uncertified.certified
assert abs(lin.error / lin.value - np.hypot(0.05, 0.02)) < 1e-3 and abs(smp.value / lin.value - 1) < 0.01
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `size_for`, `nyquist_report` and `resolution_report` size and check grids before a number is trusted;
#   `measured_end` reads an end against a band fixed in harmonic orders and flags one at the top of the range;
#   `ensemble_convergence` checks the yield, the knee and the end over nodes and grids, reading the grid's end against
#   a fixed band; an ensemble end to quote comes from an unbiased estimator with its interval (`end_with_uncertainty`).
# - `refine` and `uq.converge` return their history and admit failure; `richardson` extrapolates a known order.
# - `fock_guard`, `rank_guard`, `component_guard` and `minimal_noise` are the truncation, budget and physicality
#   guards.
# - `FieldHamiltonian`, `propagate`, `adaptive_propagate` and `convergence_order` are the shared propagators with
#   their measured order.
# - `uq.Contribution`, `Budget`, `Certificate`, `UncertainValue`, `require_certified`, `propagate_linear` and
#   `propagate_sampling` carry what is known about a number. Answers of the question layer use them (notebook 0.9).
# - Next: typed results, files, recipes and provenance (notebook 0.13). Statistical inference and evidence in depth:
#   chapter 7 ([Detection, inference and evidence](../07_detection_inference_evidence/README.md)).
