# %% [markdown]
# Two general cores sit under the engines of the later chapters.
#
# The **generalized ensemble** (`ultrafastq.ensembles`) is a set of weighted members, which can be parameters (shot
# intensities, focal-volume shells), states or channels. One object serves the intensity ensemble of a quantum driver,
# the focal-volume average, shot-to-shot jitter and fluctuating channels, and it carries the two reports those
# averages need: `bias_report` (an average of an observable against the observable of the averaged member) and
# `validity`. The ordering rules say what a phase-space average reproduces.
#
# The **hybrid CV $\otimes$ DV core** (`ultrafastq.hybrid`) holds joint states of matter (a few levels, a ladder, imported
# channels) and a quantized field (a truncated Fock space), propagates them exactly, and measures entanglement,
# purity and conditional states across the matter|field cut. Every construction records its truncation evidence.
#
# **You will learn**
# - node schemes for an intensity law, exact and stratified, and a convergence report that admits failure;
# - the bias of evaluating an observable at the mean, for parameters and for states;
# - what a Husimi (anti-normally ordered) average gets wrong, and by how much;
# - the hybrid state, its diagnostics, vacuum Rabi oscillations and the entanglement they make, conditioning, the
#   refusals of the core, a time-step certificate, and a free-electron ladder against its classical limit.
#
# Library modules used: `ultrafastq.ensembles`, `ultrafastq.hybrid`, `ultrafastq.states`, `ultrafastq.gaussian_multimode`,
# `ultrafastq.states.convert`, `ultrafastq.capability`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import ensembles, hybrid
from ultrafastq.states import intensity_correlation_orders, intensity_distribution
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The hybrid source of section 4 as a card, built here for the drawing with its values: a two-level atom resonantly
# coupled to one field mode of four Fock levels ($g = 0.3$), and the vacuum Rabi oscillation $\cos^2(gt)$ its
# excited population follows.

# %%
viz.draw(hybrid.JaynesCummingsSource(g=0.3, n_fock=4))

# %% [markdown]
# ## 1. Ensembles of parameters: node schemes
#
# The shot intensity of single-mode bright squeezed vacuum follows a gamma law of shape $1/2$ (notebook 0.2), with
# moments $\langle I^k\rangle/\langle I\rangle^k = (2k-1)!! = 1, 3, 15, 105$. `gauss_gamma_nodes(shape, mean, n)` places
# Gauss-Laguerre nodes on the law, exact for every polynomial moment of degree below $2n$. `stratified_nodes` places
# equal-weight nodes at the midpoints of the cumulative distribution of any tabulated density: robust, but slow for a
# heavy tail. `Ensemble.convergence` refines the node number and returns a `ConvergenceReport` with its whole history;
# here it does not reach 1 % on $\langle I^2\rangle$ by 128 nodes, and says so.

# %%
exact = intensity_correlation_orders([1, 2, 3, 4], n_modes=1)
gg = ensembles.gauss_gamma_nodes(0.5, 1.0, 12)
gg_moments = [gg.average(lambda m, k=k: m["intensity"] ** k) for k in (1, 2, 3, 4)]
print(f"Gauss-gamma, {gg.n_members} nodes: moments {np.round(gg_moments, 10)}; exact {exact}")

I, P = intensity_distribution("bsv", 1.0, n_modes=1, n_points=4000)
strat = ensembles.stratified_nodes(I, P, 24, key="intensity")
print(f"stratified, 24 nodes: moments {np.round([strat.average(lambda m, k=k: m['intensity'] ** k) for k in (1, 2, 3)], 3)}")
report = strat.convergence(lambda m: m["intensity"] ** 2, [8, 16, 32, 64, 128],
                           lambda n: ensembles.stratified_nodes(I, P, n, key="intensity"), tol=1e-2)
print(f"convergence of <I^2> in the node number: converged {report.converged}, last relative change {report.change:.3f}")
print("history:", [(int(n), round(v, 4)) for n, v in report.history])
print("validity:", strat.validity())

# %% [markdown]
# The two node schemes as `viz.draw` shows a parameter ensemble, each node's weight at its intensity with the
# weighted mean marked: the 12 Gauss-gamma nodes, whose weights fall over sixteen decades (drawn on a logarithmic
# axis) while their mean intensity is exactly 1, and the 24 stratified nodes of equal weight, whose mean, 0.974,
# falls short of 1 by the tail they leave out. The badges, ✓, check that the weights sum to one.

# %%
display(viz.draw(gg), viz.draw(strat))

# %% [markdown]
# ## 2. The bias of the mean
#
# `bias_report(observable)` compares the ensemble average of an observable with the observable of the averaged
# member. For a multiphoton yield $\propto I^q$ the difference is the whole effect of the fluctuations: the average is
# $(2q-1)!!$ times the yield at the mean intensity. A focal volume is another parameter ensemble: `focal_volume` gives
# the shells of a thin target in a Gaussian focus, whose intensity density is $\propto 1/I$.

# %%
bias = {}
for q in (1, 2, 3, 5):
    b = gg.bias_report(lambda m, q=q: m["intensity"] ** q)
    bias[q] = b
    print(f"yield ~ I^{q}: ensemble average {float(b['ensemble_average']):8.2f}, at the mean intensity "
          f"{float(b['observable_of_mean']):.2f}, relative bias {b['relative_bias']:.1f}")
focus = ensembles.focal_volume(16, peak=1.0, geometry="thin")
print(f"thin target in a focus: {focus.n_members} shells, mean intensity {focus.average(lambda m: m['intensity']):.4f} "
      f"of the peak; closed form (1 - 1e-3)/ln(1e3) = {(1 - 1e-3) / np.log(1e3):.4f}")

# %% [markdown]
# The same holds for ensembles of states. A coherent state with a random phase (32 phases, $|\alpha|^2 = 4$) is a
# mixture whose first and second moments are those of a thermal Gaussian state (`mean_member`). Its photon statistics
# are not: every member is Poissonian, so the mixture has $g^{(2)} = 1$, while the Gaussian with its moments would have
# $g^{(2)} = 2$. Moments are not the state.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState


def nbar_of(s):
    mu, cov = np.asarray(s.mean, float), np.asarray(s.cov, float)
    return 0.5 * (mu @ mu + np.trace(cov)) - 0.5


def factorial2_of(s):                                  # <n(n-1)> = Var n + <n>^2 - <n> of a Gaussian mode
    mu, cov = np.asarray(s.mean, float), np.asarray(s.cov, float)
    return 0.5 * np.trace(cov @ cov) + mu @ cov @ mu - 0.25 + nbar_of(s) ** 2 - nbar_of(s)


phases = np.linspace(0, 2 * np.pi, 32, endpoint=False)
alpha = 2.0
members = [MultimodeGaussianState(np.sqrt(2) * alpha * np.array([np.cos(ph), np.sin(ph)]), 0.5 * np.eye(2)) for ph in phases]
diffused = ensembles.Ensemble(np.ones(32), members, "state")
mean_state = diffused.mean_member()
g2_mixture = diffused.average(factorial2_of) / diffused.average(nbar_of) ** 2
g2_moment_matched = factorial2_of(mean_state) / nbar_of(mean_state) ** 2
print(f"mean member: mean {np.round(mean_state.mean, 12) + 0.0}, covariance diagonal {np.diag(mean_state.cov).round(6)} "
      f"(thermal: nbar + 1/2 = {alpha**2 + 0.5})")
print(f"g2 of the phase-diffused mixture {g2_mixture:.6f}; g2 of the Gaussian with its moments {g2_moment_matched:.6f}")

# %% [markdown]
# The phase-diffused mixture as `viz.draw` shows an ensemble of states: the Wigner function of the mixture, a ring
# of radius $\sqrt2|\alpha|$, where the thermal Gaussian with the same moments would be a single peak at the origin.

# %%
viz.draw(diffused)

# %% [markdown]
# ## 3. Operator ordering of phase-space averages
#
# An average of classical responses over the driver's phase-space law reproduces a definite operator ordering
# (`ensembles.ordering`). Over a positive $P$ function (coherent and thermal light) it gives normally ordered moments,
# those of photon counting, exactly. Squeezed light has no positive $P$; its Husimi average gives anti-normally ordered
# moments, which overstate a $k$-photon observable by $k^2 g^{(k-1)}/(g^{(k)}\bar n) + O(1/\bar n^2)$: $k^2/\bar n$ for
# coherent light, $k/\bar n$ for thermal light, $k^2/((2k-1)\bar n)$ for squeezed vacuum. Squeezing and antibunching are
# out of reach of any positive-weight average. `average_validity` states this for a driver, and the question layer
# applies it to every answer (notebook 0.9).

# %%
for kind, obs in (("coherent", "incoherent"), ("thermal", "incoherent"), ("bsv", "incoherent"), ("bsv", "squeezing")):
    v = ensembles.average_validity(kind, observable=obs)
    print(f"{kind:9s} {obs:10s} -> {v['status']:12s} {v['notes'][0]}")
print(f"\n{'state':16s} {'k':>2s} {'Husimi error':>13s} {'leading term':>13s}   (nbar = 100)")
order_rows = []
for state in ("coherent", "thermal", "squeezed_vacuum"):
    for k in (1, 2, 4):
        e = ensembles.ordering_error(k, 100.0, state)
        order_rows.append((state, k, e["relative_error"], e["leading"]))
        print(f"{state:16s} {k:2d} {e['relative_error']:13.5f} {e['leading']:13.5f}")

# %% [markdown]
# ## 4. The hybrid state and its diagnostics
#
# A `HybridState` lives on $\mathcal H_{\rm matter}\otimes\mathcal H_{\rm field}$: a `MatterSpec` (here a two-level atom)
# and a `FieldSpec` (one mode truncated at `dims` Fock levels, in the lab frame or displaced for a bright mode). Every
# construction records `HybridDiagnostics`: the Schmidt rank across the matter|field cut, the population of the
# highest Fock level (the truncation evidence) and, in a displaced frame, the residual mean.
#
# The Jaynes-Cummings source couples the atom resonantly to the mode, $H = g(\sigma_+a + \sigma_-a^\dagger)$. Starting
# from $|e, 0\rangle$, the excitation swaps between atom and field, $P_e(t) = \cos^2(gt)$ (vacuum Rabi oscillation), and
# the two are entangled in between, with one full bit at $gt = \pi/4$.

# %%
jc = hybrid.JaynesCummingsSource(g=0.3, n_fock=4)
gen = jc.generator()
psi0 = hybrid.HybridState.product(np.array([1.0, 0.0]), np.eye(jc.n_fock)[0], gen.matter, gen.field)
print(psi0, "\n", psi0.diagnostics)
times = np.linspace(0.0, 12.0, 241)
Pe_op = np.kron(np.diag([1.0, 0.0]), np.eye(jc.n_fock))           # matter basis (e, g)
run = hybrid.propagate(psi0, gen, times, method="expm", store=True, observables={"Pe": Pe_op})
Pe = run["expect"]["Pe"].real
ent = np.array([hybrid.entanglement(hybrid.HybridState(v, gen.matter, gen.field, pure=True)) for v in run["history"]])
print(f"largest |P_e - cos^2(gt)| = {np.abs(Pe - np.cos(0.3 * times[1:]) ** 2).max():.1e}; "
      f"largest entanglement {ent.max():.6f} bits")

fig, ax = plt.subplots()
ax.plot(0.3 * times[1:], Pe, label="$P_e(t)$, hybrid core")
ax.plot(0.3 * times, np.cos(0.3 * times) ** 2, "k:", label=r"$\cos^2(gt)$")
ax.plot(0.3 * times, ent, label="entanglement entropy (bits)")
ax.set(xlabel="$gt$", ylabel="population / entropy", title="Vacuum Rabi oscillation (Jaynes-Cummings)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The source's dressed states: each manifold of $n$ excitations, $|e, n-1\rangle$ and $|g, n\rangle$, splits into a
# doublet $\pm g\sqrt n$ (with the four Fock levels kept, up to $n = 3$); the oscillation from $|e, 0\rangle$ beats
# the $n = 1$ doublet at $2g$.

# %%
viz.mechanism(jc, "level_scheme")

# %% [markdown]
# At $gt = \pi/4$ the state is $(|e,0\rangle - i|g,1\rangle)/\sqrt2$: one bit of entanglement by every measure, a maximally
# mixed atom. Measuring the atom in its ground state (`condition`, probability 1/2) leaves the field in the Fock state
# $|1\rangle$: a heralded single photon.

# %%
quarter = jc.exact_joint(t_end=np.pi / (4 * 0.3), n_steps=200)
measures = {m: hybrid.entanglement(quarter, m) for m in ("entropy", "log_negativity", "schmidt_rank")}
matter_purity = hybrid.purity(hybrid.reduce_matter(quarter))
print("entanglement:", {k: round(v, 6) for k, v in measures.items()}, f"| purity of the atom {matter_purity:.6f}")
heralded, p_g = hybrid.condition(quarter, np.diag([0.0, 1.0]), side="matter")
print(f"P(ground) = {p_g:.6f}; field populations after the herald: {np.real(np.diag(heralded.reduced_field_dm())).round(6)}")

# %% [markdown]
# The heralded field as a Wigner function: the Fock state $|1\rangle$, negative at the origin, where
# $\pi W(0, 0) = -1$.

# %%
viz.mechanism(heralded, "phase_space")

# %% [markdown]
# The joint state at $gt = \pi/4$ as `viz.draw` shows its diagnostics: the truncation evidence, a top Fock
# population of zero (the state never leaves $n \le 1$), and the Schmidt rank 2 of the entangled pair.

# %%
viz.draw(quarter.diagnostics)

# %% [markdown]
# The core refuses what it cannot represent faithfully. The reduced field here is not Gaussian, so a Gaussian reduction
# is refused (with the relative entropy of non-Gaussianity of Genoni, Paris and Banaszek). The conversion lattice of
# notebook 0.3 offers the Edgeworth state (L), which keeps the first three cumulants and says what it leaves out: this
# phase-symmetric field has no third cumulant, so its Edgeworth state is the Gaussian of its covariance, a relative
# Hilbert-Schmidt distance of 0.47 from the field. The conversion stores that distance in the state's `meta`,
# warns above 0.05, and with `tolerance=` refuses instead; the exact field is its density matrix (`reduce_field`). A
# field dimension above a stated budget is refused at construction.

# %%
import warnings

from ultrafastq.capability import Budget, BudgetExceeded, UnsupportedCapability
from ultrafastq.states.convert import convert

try:
    hybrid.reduce_field(quarter, rep="G")
except UnsupportedCapability as exc:
    print("refused (G):", exc)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    edge = convert(quarter, "L")
print(f"H -> L: {type(edge).__name__}, relative distance from the field "
      f"{edge.meta['relative_hs_distance']:.3f} (warned: {bool(caught)})")
try:
    convert(quarter, "L", tolerance=0.05)
except UnsupportedCapability as exc:
    print("refused (L, tolerance 0.05):", str(exc)[:120], "...")
try:
    hybrid.HybridState.product(np.array([1.0, 0.0]), np.eye(50)[0], gen.matter, hybrid.FieldSpec(dims=(50,)),
                               budget=Budget(fock_dimension=20))
except BudgetExceeded as exc:
    print("refused (budget):", exc)

# %% [markdown]
# ## 5. A driven emitter, with a time-step certificate
#
# The driven two-level emitter coupled weakly to one mode (`TwoLevelEmitterSource`, the oracle of the identity
# registry) has a time-dependent Hamiltonian, and the midpoint propagation is second order in the step.
# `propagate_converged` refines the number of time points until an observable (here the emitted photon number) changes
# by less than a relative tolerance, stores the `ConvergenceReport` in the state's diagnostics, and reports failure
# when the schedule runs out: the changes fall fourfold per doubling.

# %%
emitter = hybrid.TwoLevelEmitterSource(g=0.01, pts_per_cycle=120)
egen = emitter.generator()
start = hybrid.HybridState.product(np.array([0.0, 1.0]), np.eye(emitter.n_fock)[0], egen.matter, egen.field)
a_op, ad_op = hybrid.field_operators(emitter.n_fock)


def photons(s):
    return float(np.real(np.trace(s.reduced_field_dm() @ ad_op @ a_op)))


T_end = emitter.n_cycles * 2 * np.pi
final, cert = hybrid.propagate_converged(start, egen, T_end, (90, 180, 360, 720, 1440), photons, tol=2e-4)
hist = np.array(cert.history)
changes = np.abs(np.diff(hist[:, 1])) / hist[1:, 1]
print(f"converged {cert.converged} at {int(hist[-1, 0])} points; emitted photons {cert.final:.6f}")
print("relative changes per doubling:", np.round(changes, 6), "| ratios", np.round(changes[:-1] / changes[1:], 2))
print("diagnostics:", final.diagnostics.matter_rank, "matter-field Schmidt rank, top Fock population "
      f"{final.diagnostics.field_top_population:.1e}, certificate stored: {final.diagnostics.step_convergence is not None}")
m = final.moments()
print(f"field moments (states.protocol.Moments): |alpha| = {abs(m.alpha[0]):.4e}, N = {m.normal[0, 0].real:.4e}, "
      f"|M| = {abs(m.pair[0, 0]):.4e}; squeezing coefficient {m.squeezing_coefficient():.3e}")
strict = hybrid.propagate_converged(start, egen, T_end, (90, 180, 360), photons, tol=1e-5)[1]
print(f"tolerance 1e-5 over (90, 180, 360): converged {strict.converged}, history kept: {len(strict.history)} entries")

# %% [markdown]
# The final state's diagnostics with the time-step certificate: the step change of the last doubling,
# $1.0\times10^{-4}$, against the tolerance $2\times10^{-4}$, and the truncation evidence.

# %%
viz.draw(final.diagnostics)

# %% [markdown]
# ## 6. A free-electron ladder against its classical limit
#
# A free electron passing an optical near field exchanges photons with it: photon-induced near-field electron
# microscopy (PINEM). `PINEMSource` puts the electron's energy ladder and the quantized field in one hybrid state. In
# the classical limit of a strong coherent field the energy comb is the Bessel law $P_n = J_n(2|g\alpha|)^2$; the quantum
# correction falls with the field's photon number $|\alpha|^2$.

# %%
pinem_rows = []
for alpha_f, n_fock in ((2.0, 60), (6.0, 110)):
    src = hybrid.PINEMSource(g_quantum=0.15, n_sidebands=12, n_fock=n_fock, field_alpha=alpha_f)
    joint = src.exact_joint()
    dev = float(np.abs(src.energy_comb(joint) - src.bessel_comb()).max())
    pinem_rows.append((alpha_f, dev, src.edge_population(joint)))
    print(f"|alpha|^2 = {alpha_f**2:4.0f}: largest deviation from the Bessel comb {dev:.4f}; "
          f"edge population of the ladder {src.edge_population(joint):.1e}")

# %% [markdown]
# The second source's ladder: the classical Bessel comb $J_n(2|g|)^2$ at $|g| = |g_Q\alpha| = 0.15 \cdot 6 = 0.9$
# beside the quantum ladder of coherent light with $|\alpha| = 6$ (dashed), which differs from it by 0.005 and is
# shifted by the electron's net emission into the mode, $\langle n\rangle = -|g_Q|^2$.

# %%
viz.mechanism(src, "pinem_ladder")

# %% [markdown]
# ## Checks
#
# Exact Gauss-gamma moments and the unconverged stratified history, the bias $(2q-1)!!$, the focal-volume mean, the
# phase-diffused mixture ($g^{(2)} = 1$ against 2), the ordering errors against their leading terms, the vacuum Rabi law
# and one bit of entanglement, the herald, the refusals, the second-order step certificate, and the PINEM limit.

# %%
assert np.allclose(gg_moments, exact, rtol=1e-10)
assert not report.converged and len(report.history) == 5 and report.history[-1][1] < exact[1]
assert all(abs(float(bias[q]["ensemble_average"]) - np.prod(np.arange(1, 2 * q, 2))) < 1e-8 * np.prod(np.arange(1, 2 * q, 2))
           for q in bias)
assert abs(focus.average(lambda m: m["intensity"]) - (1 - 1e-3) / np.log(1e3)) < 0.02
assert np.allclose(np.diag(mean_state.cov), alpha**2 + 0.5) and abs(g2_mixture - 1) < 1e-12 and abs(g2_moment_matched - 2) < 0.05
for state, k, err, lead in order_rows:                 # leading term + O(1/nbar^2), nbar = 100
    assert abs(err - lead) < 1.5 * k**4 / 100.0**2, (state, k)
assert ensembles.average_validity("bsv", observable="squeezing")["status"] == "outside"
assert np.abs(Pe - np.cos(0.3 * times[1:]) ** 2).max() < 1e-12 and abs(ent.max() - 1) < 1e-5
assert abs(measures["entropy"] - 1) < 1e-9 and measures["schmidt_rank"] == 2 and abs(matter_purity - 0.5) < 1e-9
assert abs(p_g - 0.5) < 1e-9 and abs(np.real(heralded.reduced_field_dm()[1, 1]) - 1) < 1e-9
assert cert.converged and np.all(np.abs(changes[:-1] / changes[1:] - 4) < 0.2) and not strict.converged
assert pinem_rows[1][1] < pinem_rows[0][1] < 0.02 and max(r[2] for r in pinem_rows) < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `ensembles.Ensemble` holds weighted parameters, states or channels; `gauss_gamma_nodes`, `stratified_nodes` and
#   `focal_volume` build them; `bias_report`, `validity` and `convergence` keep the averages honest.
# - `average_validity` and `ordering_error` say what a phase-space average reproduces and how large the ordering
#   error of a Husimi average is.
# - `hybrid.HybridState` carries matter $\otimes$ field with its truncation evidence; `propagate`,
#   `propagate_converged`, `entanglement`, `condition` and the sources (Jaynes-Cummings, the driven emitter, PINEM)
#   work on it, and the core refuses Gaussian reductions of non-Gaussian fields and dimensions beyond a budget.
# - Next: the numerical services and the uncertainty objects behind every certificate (notebook 0.12). Strong-field
#   QED with these cores: chapter 6 ([Strong-field quantum optics](../06_strong_field_quantum_optics/README.md));
#   free electrons: chapter 8 ([Free-electron and X-ray optics](../08_free_electron_and_xray_optics/README.md)).
