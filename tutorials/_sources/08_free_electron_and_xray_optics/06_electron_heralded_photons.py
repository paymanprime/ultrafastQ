# %% [markdown]
# When the optical mode starts empty, an electron can only give energy to it. The Q-PINEM operator of notebook 8.5 then
# acts on the vacuum as a displacement conditioned on the electron's energy, and the joint state becomes
#
# $$S\,|0\rangle_e|0\rangle_{\rm ph} = e^{-|g|^2/2}\sum_n \frac{(-g^*)^n}{\sqrt{n!}}\; |{-n}\rangle_e\, |n\rangle_{\rm ph}:$$
#
# an electron that lost $n$ quanta left exactly $n$ photons behind. The number of quanta lost is Poisson distributed
# with mean $|g|^2$, the same as the multiple-loss statistics of electron energy-loss spectroscopy. Detecting the
# electron's energy therefore heralds a photon-number state: a loss of one quantum heralds a single photon, with
# $g^{(2)}(0) = 0$, a loss of two quanta a photon pair with $g^{(2)}(0) = 1/2$. Feist et al. observed these
# electron-photon pairs with a photonic microresonator (Science 377, 777 (2022)) and Arend et al. used the energy loss
# to herald non-classical light from a waveguide, with antibunching for one-quantum heralds (Nat. Phys. 21, 1855 (2025)).
#
# **You will learn**
# - the number-correlated joint state from the hybrid core (`PINEMSource`, `joint_distribution`, `entanglement`), and
#   the same state in closed form (`hybrid.electron_heralded_light`);
# - heralded photon statistics and the coincidence-to-accidental ratio (`heralded_photon_statistics`, `condition`), and
#   the same heralding on the QuTiP route (`QPinemInteraction.heralded_photon_state`);
# - the electron-photon cross-correlation against the Cauchy-Schwarz bound (`expdesign.cauchy_schwarz_witness`);
# - what detector efficiency and background do to a measured $g^{(2)}(0)$, by formula and by a simulated Hanbury
#   Brown-Twiss experiment.
#
# Library modules used: `ultrafastq.hybrid`, `ultrafastq.dynamics`, `ultrafastq.qutip_bridge`, `ultrafastq.expdesign`,
# `ultrafastq.provenance`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
from scipy.stats import poisson
import ultrafastq as uq
from ultrafastq import provenance
from ultrafastq.dynamics import QPinemInteraction
from ultrafastq.expdesign import cauchy_schwarz_witness
from ultrafastq.hybrid import (PINEMSource, condition, entanglement, fock_projectors, heralded_photon_statistics,
                               joint_distribution, reduce_field)
from ultrafastq.hybrid.electron_heralded_light import (coincidence_to_accidental, coupling_from_mean_photons,
                                                       electron_photon_correlation, electron_photon_joint, hbt_simulation,
                                                       klyshko_efficiency, loss_distribution, measured_g2, photon_statistics,
                                                       unheralded_statistics)
from ultrafastq.measure import ClickDetector
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.qutip_bridge import g2_qobj, mandel_q_qobj
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
ref = provenance.PREPRINTS["2409.11300"]
print(f"reference: {ref['authors']}, '{ref['title']}', {ref['journal']} ({ref['status']})")

# %% [markdown]
# The heralding experiment as a setup: an electron on its zero-loss level crosses the near field of a mode in the
# vacuum, `PINEMSource` with $|g| = 0.3$ (§1), and the electron and the light it leaves behind go separate ways. The
# dichroic that separates them exists only in the drawing (grey, "not modelled"): the source has one output. The
# electron's energy loss is read by an ideal spectrometer and heralds the light, which a Hanbury Brown-Twiss
# arrangement measures: the balanced beam splitter of `hbt_simulation` (with 0 to 0.3 background counts per herald
# in §5) and two click detectors of efficiency 0.3.

# %%
viz.setup(viz.modelled("electrons", by="ultrafastq.hybrid.PINEMSource.exact_joint", glyph="electron_gun",
                       gives=("electron",), start="zero-loss level"),
          PINEMSource(g_quantum=0.3, n_sidebands=6, n_fock=10), viz.optics.dichroic_mirror(reflects=("quantum",)),
          [viz.arm(ElectronSpectrometer()),
           viz.arm(viz.modelled("beam splitter", by="ultrafastq.hybrid.electron_heralded_light.hbt_simulation",
                                glyph="beam_splitter", takes=("quantum",), gives=("same",), outputs=2,
                                background="0 to 0.3 per herald"),
                   [viz.arm(ClickDetector(efficiency=0.3)), viz.arm(ClickDetector(efficiency=0.3))])])

# %% [markdown]
# ## 1. The joint electron-photon state
#
# `PINEMSource(g_quantum, n_sidebands, n_fock)` with no field amplitude starts the electron on its zero-loss level and
# the mode in vacuum, and `exact_joint()` propagates the joint state on the hybrid core. The Hamiltonian does not depend
# on time, so a single exponential of it is exact, and that is what `exact_joint()` applies. The joint distribution of
# electron energy and photon number follows from projectors on both sides. The ladder index runs from $-6$ to $6$, so a
# loss of $n$ quanta is index $-n$.

# %%
G = 0.3
NS, NF = 6, 10
src = PINEMSource(g_quantum=G, n_sidebands=NS, n_fock=NF)
joint = src.exact_joint()
J = joint_distribution(joint, fock_projectors(2 * NS + 1), fock_projectors(NF))
loss = J[NS::-1].sum(axis=1)                     # probability of losing n = 0, 1, ..., NS quanta
photons = J.sum(axis=0)
diag_mass = sum(J[NS - n, n] for n in range(min(NS, NF - 1) + 1))
print(f"|g| = {G}: probability on the diagonal 'n quanta lost = n photons': {diag_mass:.12f}")
print(f"loss distribution vs Poisson(|g|^2 = {G**2}): largest difference {np.max(np.abs(loss - poisson.pmf(np.arange(NS + 1), G**2))):.1e}")
print(f"mean photon number {photons @ np.arange(NF):.6f}; electron-photon entanglement {entanglement(joint):.4f} bits, "
      f"Schmidt rank {joint.diagnostics.matter_rank}")
print(f"truncation evidence: top Fock population {joint.diagnostics.field_top_population:.1e}, ladder edge {src.edge_population(joint):.1e}")

fig, ax = plt.subplots(figsize=(5.6, 3.8))
mesh = ax.pcolormesh(np.arange(NF), np.arange(-NS, NS + 1), np.log10(J + 1e-16), shading="nearest", cmap="magma", vmin=-12, vmax=0)
ax.set(xlabel="photon number", ylabel="electron energy index (loss < 0)", xlim=(-0.5, 6.5), ylim=(-6.5, 1.5),
       title=f"joint distribution, $|g| = {G}$")
fig.colorbar(mesh, ax=ax, label=r"$\log_{10} P$")
fig.tight_layout()

# %% [markdown]
# The electron's side of this state, as the `pinem_ladder` view draws it from `src`: with the mode in the vacuum the
# electron can only lose energy, $n$ quanta with the Poisson law $e^{-|g|^2}|g|^{2n}/n!$ of mean $|g|^2 = 0.09$ (the
# quantum ladder, against the zero-loss line of no field), and the law as the coupling grows to 0.6. The view checks
# the quantum ladder against the closed form of `hybrid.electron_heralded_light` (to $2\times10^{-11}$).

# %%
viz.mechanism(src, "pinem_ladder")

# %% [markdown]
# The truncation evidence of this joint state, as `viz.draw` draws the hybrid core's diagnostics: the top Fock
# population against the limit $10^{-6}$, and the joint state's Schmidt rank with the residual of its decomposition,
# the numbers printed above.

# %%
viz.draw(joint.diagnostics)

# %% [markdown]
# ## 2. The same state in closed form
#
# `hybrid.electron_heralded_light` writes this state down directly. `coupling_from_mean_photons` turns a mean photon
# number into $|g| = \sqrt{\bar n}$, and `electron_photon_joint(g, n_max)` gives the Poisson diagonal (rows: quanta
# lost, columns: photons). `loss_distribution` is its electron marginal, and `unheralded_statistics` describes the light
# without a herald: a Poisson mixture of Fock states with $g^{(2)}(0) = 1$, because the electron keeps the phase.
# `coincidence_to_accidental` gives the CAR $1/P(n)$; the reference defines the CAR as
# $(R_{\rm signal} - R_{\rm accidental})/R_{\rm accidental}$, which is this ratio minus one. The module refuses a
# truncation that drops more than $10^{-9}$ of the Poisson weight and names the `n_max` that is enough. Moments feel the
# dropped tail more than probabilities do, so the two functions that return moments, `unheralded_statistics` and
# `electron_photon_correlation`, also refuse a truncation that drops more than $10^{-10}$ of $\langle n(n-1)\rangle$.
# The six photons that hold the joint distribution are refused for $g^{(2)}$, and the message names the eight that are
# enough. Their `antibunched` flag needs $g^{(2)} < 1 - 10^{-9}$, a margin above the precision of the moments, so
# Poisson light is not called antibunched because of rounding.

# %%
g_cf = coupling_from_mean_photons(G**2)
J_cf = electron_photon_joint(g_cf, NS)
J_engine = J[NS::-1, :NS + 1]                    # the propagated joint distribution, rows ordered by quanta lost
print(f"coupling_from_mean_photons({G**2:.2f}) = {g_cf:.6f}")
print(f"closed form against the propagated state: largest difference {np.max(np.abs(J_cf - J_engine)):.1e}")
moment_refusal = ""
try:
    unheralded_statistics(g_cf, NS)
except ValueError as err:
    moment_refusal = str(err)
    print(f"refused: {err}")
unheralded = unheralded_statistics(g_cf, 8)
print(f"unheralded light (n_max = 8): mean {unheralded['mean']:.6f} photons, g2 = {unheralded['g2']:.9f}, "
      f"antibunched: {unheralded['antibunched']}")
print(f"CAR of the one-quantum herald {coincidence_to_accidental(g_cf, 1, NS):.4f} (exp(|g|^2)/|g|^2 = {np.exp(G**2) / G**2:.4f})")
try:
    loss_distribution(2.0, 6)
except ValueError as err:
    print(f"refused: {err}")

# %% [markdown]
# ## 3. Heralding photon-number states
#
# `heralded_photon_statistics(state, loss_index, n_sidebands, n_fock)` conditions on a loss of `loss_index` quanta and
# returns the conditional photon distribution, its $g^{(2)}(0)$, and the coincidence-to-accidental ratio (CAR): the joint
# probability of the herald and the photon number against the product of the two marginals. For the number-correlated
# state the CAR of a one-quantum herald is $1/P(1) = e^{|g|^2}/|g|^2$, large when the coupling is weak.

# %%
heralds = {}
for n_loss in (1, 2, 3):
    h = heralded_photon_statistics(joint, n_loss, NS, NF)
    heralds[n_loss] = h
    print(f"loss of {n_loss} quanta: P(n) = {np.round(h['conditional_distribution'][:5], 6)}, g2 = {h['heralded_g2']:.4f} "
          f"(1 - 1/n = {1 - 1 / n_loss:.4f}), CAR = {h['car']:.1f}")
print(f"CAR of the one-quantum herald vs exp(|g|^2)/|g|^2 = {np.exp(G**2) / G**2:.3f}: {heralds[1]['car']:.3f}")

# the conditional state itself: project the electron on 'one quantum lost' and reduce to the light
proj = fock_projectors(2 * NS + 1)[NS - 1]
cond_state, p_herald = condition(joint, proj, "matter")
rho_light = reduce_field(cond_state)
print(f"herald probability {p_herald:.5f}; conditional light: <1|rho|1> = {rho_light[1, 1].real:.12f}")

# the same herald on the QuTiP route
pin = QPinemInteraction(g=G, n_electron=NS, n_photon=NF)
heralded = pin.heralded_photon_state(qt.basis(NF, 0), electron_sideband=-1)
print(f"QPinemInteraction heralded state: P(1) = {heralded.full()[1, 1].real:.12f}, g2 = {g2_qobj(heralded):.2e}, "
      f"Mandel Q = {mandel_q_qobj(heralded):.4f}")

# %% [markdown]
# ## 4. Electron-photon correlations beyond any classical model
#
# Treat the number of quanta the electron lost and the number of photons as two counts. Their cross-correlation is
# $g^{(2)}_{e\gamma} = \langle n_e n_\gamma\rangle/\langle n_e\rangle\langle n_\gamma\rangle = 1 + 1/\bar n$ here, while each
# count alone is Poissonian ($g^{(2)} = 1$). Classical fields obey the Cauchy-Schwarz inequality
# $g^{(2)}_{e\gamma} \le \sqrt{g^{(2)}_e g^{(2)}_\gamma}$; `expdesign.cauchy_schwarz_witness` tests it. We scan the
# coupling with the hybrid core and compare `electron_photon_correlation`, which computes the bound from the two
# marginals.

# %%
def correlations(state, ns, nf):
    jd = joint_distribution(state, fock_projectors(2 * ns + 1), fock_projectors(nf))
    n_e, n_g = ns - np.arange(2 * ns + 1), np.arange(nf)      # quanta lost and photon number
    pe, pg = jd.sum(axis=1), jd.sum(axis=0)
    me, mg = pe @ n_e, pg @ n_g
    return {"g2_e": (pe @ (n_e * (n_e - 1))) / me**2, "g2_ph": (pg @ (n_g * (n_g - 1))) / mg**2,
            "g2_cross": np.sum(jd * np.outer(n_e, n_g)) / (me * mg), "mean": mg}


scan = {}
for g in (0.2, 0.4, 0.6, 0.8, 1.0):
    s = PINEMSource(g_quantum=g, n_sidebands=8, n_fock=12)
    st = s.exact_joint()
    c = correlations(st, 8, 12)
    w = cauchy_schwarz_witness(c["g2_e"], c["g2_ph"], c["g2_cross"])
    closed = electron_photon_correlation(g, 20)
    scan[g] = (c, w, heralded_photon_statistics(st, 1, 8, 12)["car"], closed)
    print(f"|g| = {g:.1f}: mean photons {c['mean']:.4f}, g2_e = {c['g2_e']:.4f}, g2_ph = {c['g2_ph']:.4f}, "
          f"g2_cross = {c['g2_cross']:.3f} (closed form {closed['g2_cross']:.3f}, bound {closed['classical_bound']:.3f}); "
          f"Cauchy-Schwarz ratio {w['ratio']:.2f}, violated: {w['violated']}")

gs = np.array(list(scan))
fig, ax = plt.subplots()
ax.semilogy(gs**2, [scan[g][0]["g2_cross"] for g in gs], "o-", label=r"$g^{(2)}_{e\gamma}$")
ax.semilogy(gs**2, [scan[g][2] for g in gs], "s-", label="CAR of the one-quantum herald")
ax.axhline(1.0, color="k", ls=":", lw=1, label="classical bound $\\sqrt{g^{(2)}_e g^{(2)}_\\gamma} = 1$")
ax.set(xlabel=r"mean photon number per electron $|g|^2$", title="electron-photon correlations")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. What a detector does to the heralded $g^{(2)}(0)$
#
# A heralded single photon is measured in a Hanbury Brown-Twiss (HBT) setup: a beam splitter, two detectors, and the
# coincidence rate over the product of the singles. Loss alone cannot fake or spoil the antibunching, because a lossy
# Fock state keeps its $g^{(2)}(0)$; uncorrelated background counts can. `measured_g2(distribution, efficiency,
# background)` gives the photon-number value of the detected light, $\langle n(n-1)\rangle/\langle n\rangle^2$ with loss
# and a Poisson background. `hbt_simulation` samples the experiment herald by herald with a seeded generator and click
# detectors, as experiments use; the two agree when clicks are rare. `klyshko_efficiency` gives the heralding efficiency
# $1 - (1-\eta)^n$ of an $n$-quantum herald.

# %%
p1 = heralds[1]["conditional_distribution"]
p2 = heralds[2]["conditional_distribution"]
print(f"heralded |1>: photon_statistics -> {photon_statistics(p1)}")
for eta in (1.0, 0.3, 0.05):
    print(f"efficiency {eta:4.2f}, no background: measured g2 = {measured_g2(p1, efficiency=eta):.2e}")
backgrounds = np.linspace(0.0, 0.3, 31)
eta = 0.3
g2_formula = np.array([measured_g2(p1, efficiency=eta, background=b) for b in backgrounds])
sim_points = (0.0, 0.05, 0.15, 0.3)
g2_sim = [hbt_simulation(p1, efficiency=eta, background=b, n_shots=200_000, seed=5)["g2"] for b in sim_points]
for b, gsim in zip(sim_points, g2_sim):
    print(f"efficiency {eta}, background {b:.2f} counts per herald: formula {measured_g2(p1, efficiency=eta, background=b):.3f}, "
          f"HBT simulation {gsim:.3f}")
b_half = backgrounds[np.argmin(np.abs(g2_formula - 0.5))]
print(f"g2 reaches the single-photon threshold 1/2 at about {b_half:.2f} background counts per herald")
g2_pair_sim = hbt_simulation(p2, efficiency=eta, n_shots=200_000, seed=6)["g2"]
g2_pair_clicks = 0.5 / (1 - eta / 4) ** 2               # two photons on click detectors of efficiency eta
print(f"two-quantum herald: photon-number g2 = {measured_g2(p2, efficiency=eta):.3f}; with click detectors "
      f"(1/2)/(1 - eta/4)^2 = {g2_pair_clicks:.3f}, HBT simulation {g2_pair_sim:.3f}")
print(f"Klyshko efficiency at eta = {eta}: one-quantum herald {klyshko_efficiency(1, eta):.3f}, "
      f"two-quantum herald {klyshko_efficiency(2, eta):.3f}")

fig, ax = plt.subplots()
ax.plot(backgrounds, g2_formula, lw=2, label="measured_g2 (closed form)")
ax.plot(sim_points, g2_sim, "ko", label="hbt_simulation (200,000 heralds)")
ax.axhline(0.5, color="C3", ls=":", label="single-photon threshold 1/2")
ax.set(xlabel="uncorrelated background counts per herald", ylabel=r"measured $g^{(2)}(0)$",
       title=f"one-quantum herald, detection efficiency {eta}")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The joint distribution is number-correlated with Poisson weights of mean $|g|^2$, and the closed form of
# `electron_heralded_light` equals the propagated state, with Poissonian unheralded light that is not flagged as
# antibunched, and a truncation too short for its moments is refused; heralded states are Fock states
# with $g^{(2)}(0) = 1 - 1/n$ and the one-quantum CAR is $e^{|g|^2}/|g|^2$; conditioning, the heralding statistics and
# the QuTiP route agree; the cross-correlation is $1 + 1/\bar n$ and violates the Cauchy-Schwarz bound; loss leaves
# $g^{(2)}(0) = 0$, background raises it, and the sampled HBT experiment agrees with the formula.

# %%
assert abs(diag_mass - 1) < 1e-10
assert np.max(np.abs(loss - poisson.pmf(np.arange(NS + 1), G**2))) < 1e-10
assert np.max(np.abs(J_cf - J_engine)) < 1e-10 and abs(unheralded["g2"] - 1) < 1e-9 and abs(g_cf - G) < 1e-12
assert not unheralded["antibunched"] and "n(n-1)" in moment_refusal and "n_max >= 8" in moment_refusal
assert abs(coincidence_to_accidental(g_cf, 1, NS) - np.exp(G**2) / G**2) < 1e-9
for n_loss, h in heralds.items():
    assert abs(h["heralded_g2"] - (1 - 1 / n_loss)) < 1e-9 and h["conditional_distribution"][n_loss] > 1 - 1e-9
assert abs(heralds[1]["car"] - np.exp(G**2) / G**2) < 1e-6
assert abs(rho_light[1, 1].real - 1) < 1e-10 and abs(p_herald - heralds[1]["coincidence"]) < 1e-12
assert heralded.full()[1, 1].real > 1 - 1e-10 and g2_qobj(heralded) < 1e-10
for g, (c, w, car, closed) in scan.items():
    assert abs(c["g2_cross"] - (1 + 1 / c["mean"])) < 1e-4 and abs(c["g2_e"] - 1) < 1e-4 and abs(c["g2_ph"] - 1) < 1e-4
    assert w["violated"] and abs(c["mean"] - g**2) < 1e-4
    assert abs(closed["g2_cross"] - c["g2_cross"]) < 1e-4 and abs(closed["classical_bound"] - 1) < 1e-9
    assert closed["cauchy_schwarz_violation"]
assert all(abs(measured_g2(p1, efficiency=e)) < 1e-12 for e in (1.0, 0.3, 0.05))
assert np.all(np.diff(g2_formula) > 0)
assert all(abs(gsim - measured_g2(p1, efficiency=eta, background=b)) < 0.05 for b, gsim in zip(sim_points, g2_sim))
assert abs(measured_g2(p2, efficiency=eta) - 0.5) < 1e-9 and abs(g2_pair_sim - g2_pair_clicks) < 0.03
assert abs(klyshko_efficiency(1, eta) - eta) < 1e-12 and abs(klyshko_efficiency(2, eta) - (1 - (1 - eta) ** 2)) < 1e-12
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - An electron crossing an empty mode leaves a number-correlated pair: $n$ quanta lost, $n$ photons made, with Poisson
#   weights of mean $|g|^2$. The hybrid core propagates it and `hybrid.electron_heralded_light` writes it in closed
#   form; without a herald the light is Poissonian.
# - Detecting the energy loss heralds Fock states: a single photon for one quantum, $g^{(2)}(0) = 1/2$ for two.
# - The electron-photon cross-correlation $1 + 1/\bar n$ breaks the classical Cauchy-Schwarz bound by a wide margin at
#   weak coupling, where the CAR is large.
# - Detector loss does not spoil the heralded antibunching; uncorrelated background does, and sets the experimental
#   limit.
# - Next: shaping the electron before the interaction turns the herald into a cat-state source ([8.7](07_electron_heralded_cats.ipynb)). Detector models
#   and statistical tests in general: [chapter 7](../07_detection_inference_evidence/README.md).
