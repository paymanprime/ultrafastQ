# %% [markdown]
# In notebook 8.1 the light was classical. Quantize the optical mode (annihilation operator $a$) and the electron's
# energy ladder (the shift $b$, which lowers the energy by $\hbar\omega$), and the interaction becomes the scattering
# operator
#
# $$S = \exp\big(g\, b^\dagger a - g^*\, b\, a^\dagger\big),$$
#
# the quantum PINEM or Q-PINEM interaction (Kfir, Phys. Rev. Lett. 123, 103602 (2019); Ben Hayun et al., Sci. Adv. 7,
# eabe4270 (2021)). $S$ conserves the total number of quanta, electron energy index plus photon number. For an electron
# that starts on a single energy level, the probability that it ends $k$ quanta higher is therefore
#
# $$P_k = \sum_n p_n\, \big|\langle n-k|\,D(|g|)\,|n\rangle\big|^2 ,$$
#
# a linear map of the light's photon-number distribution $p_n$, with $D$ the displacement operator. The electron
# spectrum knows the light's photon statistics and nothing else about it. This notebook shows how.
#
# **You will learn**
# - electron spectra after coherent, thermal, Fock and squeezed-vacuum light of the same mean photon number
#   (`QPinemInteraction`), and the exact sum rules they all share;
# - that the classical Bessel comb is the limit of many photons, with a quantum correction of order $1/\bar n$ and an
#   electron-light entanglement that vanishes with it (`hybrid.PINEMSource`);
# - that at weak coupling the gain sidebands measure factorial moments, $P_{+k} \approx |g|^{2k}\langle a^{\dagger k}a^k\rangle/(k!)^2$,
#   so $g^{(2)}(0) \approx 4P_{+2}/P_{+1}^2$;
# - what a simulated electron spectrum determines about the light: a maximum-likelihood fit (`reconstruct_density_matrix`)
#   recovers $\bar n$ and $g^{(2)}(0)$, while its identifiability warning says that $p_n$ itself is not determined.
#
# Library modules used: `ultrafastq.dynamics` (`QPinemInteraction`, `reconstruct_density_matrix`), `ultrafastq.hybrid`,
# `ultrafastq.states`, `ultrafastq.qutip_bridge`, `ultrafastq.viz`. QuTiP is required.

# %%
import warnings

import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import ultrafastq as uq
from ultrafastq.dynamics import QPinemInteraction, reconstruct_density_matrix
from ultrafastq.hybrid import PINEMSource, entanglement
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.qutip_bridge import g2_qobj
from ultrafastq.states.core import coherent_pn, g2_from_pn, squeezed_vacuum_pn, thermal_pn
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}, qutip {qt.__version__}")

# %% [markdown]
# ## 1. One coupling, four kinds of light
#
# `QPinemInteraction(g, n_electron, n_photon)` builds $S$ on a ladder of $2n_{\rm electron}+1$ levels times $n_{\rm photon}$
# Fock states, and `sideband_probabilities(ket)` returns the electron spectrum after a pure light state. Mixed light,
# such as thermal light, follows from linearity: the spectra of the Fock states $|n\rangle$ form a response matrix
# $M_{kn}$, and $P = Mp$. All four states below have $\bar n = 2$ photons; the squeezed vacuum has $\sinh^2 r = 2$.
#
# The scattering operator is unitary on the truncated spaces, so a spectrum sums to one whatever the cutoffs.
# `scatter` therefore warns when an edge sideband or the top Fock state holds more than $10^{-6}$ after the
# interaction. The helper `spectrum` below returns those warnings as text. The Fock states near the top of the space
# cannot take the photons the electron emits, so their columns of $M$ are those of the truncated model: the cell
# prints where they begin and how much weight each kind of light puts there. The squeezed vacuum, whose
# photon-number tail falls only as $(2/3)^{n/2}$, is the one state that reaches them, and `scatter` says so.

# %%
def spectrum(interaction, state):
    """The electron spectrum after `state`, and what `scatter` says about the cutoffs (its warnings, as text)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        P = interaction.sideband_probabilities(state)
    return P, [str(w.message) for w in caught]


G, NE, NPH = 0.5, 14, 50
NBAR = 2.0
pin = QPinemInteraction(g=G, n_electron=NE, n_photon=NPH)
k = np.arange(-NE, NE + 1)
columns = [spectrum(pin, qt.basis(NPH, n)) for n in range(NPH)]
M = np.array([P for P, _ in columns]).T
not_held = [n for n, (_, notes) in enumerate(columns) if notes]
print(f"response matrix {M.shape}: columns sum to 1 within {np.max(np.abs(M.sum(axis=0) - 1)):.1e}, "
      f"largest edge population {max(M[0].max(), M[-1].max()):.1e}")
print(f"`scatter` warns for the Fock states n >= {not_held[0]}: they emit into the top of the space of {NPH} states")

r_sq = np.arcsinh(np.sqrt(NBAR))
kets = {"coherent": qt.coherent(NPH, np.sqrt(NBAR)), "Fock |2>": qt.basis(NPH, 2),
        "squeezed vacuum": qt.squeeze(NPH, r_sq) * qt.basis(NPH, 0)}
pn = {name: np.abs(ket.full().ravel()) ** 2 for name, ket in kets.items()}
pn["thermal"] = thermal_pn(NBAR, NPH - 1) / thermal_pn(NBAR, NPH - 1).sum()
spectra = {name: M @ p for name, p in pn.items()}
n_ph = np.arange(NPH)
cutoff_notes = {}
for name, ket in kets.items():
    direct, cutoff_notes[name] = spectrum(pin, ket)
    print(f"{name:16s} direct spectrum vs M p: {np.max(np.abs(direct - spectra[name])):.1e}; weight on n >= "
          f"{not_held[0]}: {pn[name][not_held[0]:].sum():.1e}")
    for note in cutoff_notes[name]:
        print(f"    UserWarning: {note}")

print(f"\n{'light':16s} {'mean n':>7s} {'g2':>6s} {'P_-1':>7s} {'P_0':>7s} {'P_+1':>7s} {'<k>':>8s} {'Var k':>7s}")
for name in ("coherent", "thermal", "Fock |2>", "squeezed vacuum"):
    P, p = spectra[name], pn[name]
    mean_k = P @ k
    print(f"{name:16s} {p @ n_ph:7.4f} {g2_from_pn(p):6.3f} {P[NE - 1]:7.4f} {P[NE]:7.4f} {P[NE + 1]:7.4f} "
          f"{mean_k:8.5f} {P @ k**2 - mean_k**2:7.4f}")
print(f"exact for every diagonal state: <k> = -|g|^2 = {-G**2}, Var k = |g|^2 (2 n + 1) = {G**2 * (2 * NBAR + 1)}")

# %% [markdown]
# The measurement of this section as a setup: an electron on its zero-loss level and a light mode of $\bar n = 2$
# (the coherent state here; the table also sends thermal, Fock and squeezed-vacuum light of the same mean) meet in
# the quantum PINEM interaction `pin` ($|g| = 0.5$, 29 electron levels, 50 Fock states), and the electron's energy
# is read by an ideal spectrometer, the default `ElectronSpectrometer` (the notebook reads the sideband
# probabilities), while the light mode leaves in an open arm. The dichroic that separates them exists only in the
# drawing (grey, "not modelled"): the interaction has one output.

# %%
viz.setup((viz.modelled("electrons", by="ultrafastq.dynamics.QPinemInteraction.electron_zero", glyph="electron_gun",
                        gives=("electron",)),
           viz.sources.state(pn=coherent_pn(np.sqrt(NBAR), NPH - 1), label="coherent light, n̄ = 2")),
          pin, viz.optics.dichroic_mirror(reflects=("quantum",)),
          [viz.arm(ElectronSpectrometer()), viz.arm(name="light mode")])

# %%
fig, ax = plt.subplots(figsize=(7.0, 3.8))
width = 0.2
for i, name in enumerate(("coherent", "thermal", "Fock |2>", "squeezed vacuum")):
    ax.bar(k + (i - 1.5) * width, spectra[name], width=width, label=f"{name} (g2 = {g2_from_pn(pn[name]):.2f})")
ax.set(xlabel="electron energy change $k$ (units of $\\hbar\\omega$)", ylabel="probability $P_k$", xlim=(-6.5, 6.5),
       title=f"Q-PINEM spectra at $|g| = {G}$, $\\bar n = {NBAR:.0f}$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The coherent case of the table, as the `pinem_ladder` view draws it from `pin`: the electron's ladder after
# coherent light of $|\beta| = \sqrt 2$ ($\bar n = 2$) beside the classical Bessel comb of the same mean coupling,
# $|g\beta| = 0.71$, which it misses by up to 0.057, and shifted by the net emission
# $\langle k\rangle = -|g|^2 = -0.25$ of the table; then the classical comb as the coupling grows to 1.41.

# %%
viz.mechanism(pin, "pinem_ladder", beta=np.sqrt(NBAR), photons="coherent", n_photon=NPH, n_max=NE)

# %% [markdown]
# The mean and the variance of the electron's energy change are the same for all four (the squeezed vacuum deviates in
# the fifth digit, through its truncation at 50 photons): an exact consequence of the displacement form,
# $\langle k\rangle = -|g|^2$ (spontaneous emission) and $\mathrm{Var}\,k = |g|^2(2\bar n + 1)$. The
# photon statistics live in the shape of the spectrum, in its higher moments. Because $P$ depends on $p_n$ alone, a
# coherent state and its phase-randomised version (the Poisson mixture) give the same spectrum; a single interaction
# with an electron in one energy state cannot see the optical phase.

# %%
poisson_mixture = coherent_pn(np.sqrt(NBAR), NPH - 1)
print(f"coherent ket vs Poisson mixture: largest spectrum difference {np.max(np.abs(pin.sideband_probabilities(kets['coherent']) - M @ poisson_mixture)):.1e}")
print(f"g2 of the kets through the QuTiP bridge: " + ", ".join(f"{n} {g2_qobj(kt):.3f}" for n, kt in kets.items() if n != "Fock |2>")
      + f", Fock |2> {g2_qobj(kets['Fock |2>']):.3f}")

# %% [markdown]
# ## 2. The classical comb is the many-photon limit
#
# Keep the effective coupling $|g\alpha| = 0.9$ fixed and raise the coherent amplitude $\alpha$. The hybrid core's
# `PINEMSource` propagates the joint electron-light state for this Hamiltonian, reports the truncation evidence (edge
# population of the ladder, top Fock population) and offers the classical comb `bessel_comb` for comparison. The
# deviation from $J_k^2(2|g\alpha|)$ falls as $1/|\alpha|^2 = 1/\bar n$, and the electron-light entanglement falls
# as well, more slowly: a bright classical field leaves the electron in a pure state.

# %%
G_EFF = 0.9
alphas = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
dev, ent = [], []
for alpha in alphas:
    src = PINEMSource(g_quantum=G_EFF / alpha, n_sidebands=12, n_fock=int((alpha + 7) ** 2), field_alpha=alpha)
    joint = src.exact_joint()
    dev.append(np.max(np.abs(src.energy_comb(joint) - src.bessel_comb())))
    ent.append(entanglement(joint))
    print(f"alpha = {alpha:3.1f} (n = {alpha**2:5.2f}): max |P_k - J_k^2| = {dev[-1]:.2e}, times n = {dev[-1] * alpha**2:.3f}; "
          f"entanglement {ent[-1]:.3f} bits; edge {src.edge_population(joint):.0e}, top Fock {joint.diagnostics.field_top_population:.0e}")

nbar_scan = np.array(alphas) ** 2
fig, ax = plt.subplots()
ax.loglog(nbar_scan, dev, "o-", label=r"max $|P_k - J_k^2(2|g\alpha|)|$")
ax.loglog(nbar_scan, ent, "s-", label="electron-light entanglement (bits)")
ax.loglog(nbar_scan, 0.2 / nbar_scan, "k:", lw=1, label=r"$0.2/\bar n$")
ax.set(xlabel=r"mean photon number $\bar n = |\alpha|^2$", ylabel="deviation; entanglement (bits)",
       title=r"towards the classical comb at fixed $|g\alpha| = 0.9$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The truncation evidence of the brightest run of this loop ($\alpha = 6$, 169 Fock states), as `viz.draw` draws the
# hybrid core's diagnostics of its joint state: the top Fock population, $4\times10^{-55}$ against the limit
# $10^{-6}$, and the joint state's Schmidt rank, 5, with the residual of its decomposition.

# %%
viz.draw(joint.diagnostics)

# %% [markdown]
# ## 3. Weak coupling: the gain sidebands count photon pairs
#
# To lowest order in $g$ the electron gains $k$ quanta only by absorbing $k$ photons, with amplitude
# $(g^k/k!)\langle n-k|a^k|n\rangle$. Summed over $p_n$ this gives $P_{+k} \approx |g|^{2k}\langle a^{\dagger k}a^k\rangle/(k!)^2$:
# the first gain sideband measures $\bar n$, the second the pair correlation, and their ratio $4P_{+2}/P_{+1}^2$ is
# $g^{(2)}(0)$ up to corrections of order $|g|^2\bar n$. The loss side carries the spontaneous emission:
# $P_{-1} - P_{+1} \approx |g|^2$.

# %%
GW = 0.05
pin_w = QPinemInteraction(g=GW, n_electron=6, n_photon=NPH)
M_w = np.array([spectrum(pin_w, qt.basis(NPH, n))[0] for n in range(NPH)]).T      # the top columns as in section 1
g2_est = {}
print(f"|g| = {GW}: {'light':16s} {'P_+1/|g|^2':>11s} {'(P_-1-P_+1)/|g|^2':>18s} {'4 P_+2/P_+1^2':>14s} {'true g2':>8s}")
for name, p in pn.items():
    P = M_w @ p
    g2_est[name] = 4 * P[6 + 2] / P[6 + 1] ** 2
    print(f"{'':10s}{name:16s} {P[7] / GW**2:11.4f} {(P[5] - P[7]) / GW**2:18.4f} {g2_est[name]:14.4f} {g2_from_pn(p):8.4f}")

# %% [markdown]
# ## 4. What an electron spectrum determines
#
# A real experiment records electrons one by one. Draw $10^6$ electrons from each spectrum at $|g| = 0.5$ and fit $p_n$
# by maximum likelihood. The measurement on the light is the POVM $E_k = \sum_n M_{kn}|n\rangle\langle n|$, so
# `reconstruct_density_matrix` (written for electron tomography in notebook 8.4) applies unchanged and stays diagonal.
# First count what the data can fix. The 29 sideband probabilities are 29 linear combinations of the 50 numbers $p_n$,
# and only 25 of them are independent: the singular values of $M$ fall from 2 to $10^{-16}$, and counting noise hides
# the smallest of the rest. The fit reports this and warns that the data do not determine $p_n$. They do determine the
# low moments. $\mathrm{Var}\,k = |g|^2(2\bar n+1)$ fixes $\bar n$, and $\langle k^4\rangle$, a quadratic in $n$ for
# each Fock state, fixes $\langle n^2\rangle$ and hence $g^{(2)}(0)$; any $p_n$ that reproduces the spectrum shares
# them. The sum rule also gives $\bar n$ directly from the counts, with a standard error from their fourth moment, as
# a second route. The squeezed vacuum needs about 5300 iterations to reach the default tolerance, so the fits get
# 10000.

# %%
rng = np.random.default_rng(11)
povm_light = [np.diag(M[i]) for i in range(M.shape[0])]
sv = np.linalg.svd(M, compute_uv=False)
print(f"response matrix: {M.shape[0]} outcomes, {M.shape[1]} photon numbers, {np.sum(sv > 1e-10 * sv[0])} singular values "
      f"above 1e-10 of the largest (from {sv[0]:.1f} down to {sv[-1]:.0e})")
fits = {}
for name in ("coherent", "thermal", "Fock |2>", "squeezed vacuum"):
    counts = rng.multinomial(10**6, spectra[name] / spectra[name].sum())
    freq = counts / counts.sum()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rec = reconstruct_density_matrix(freq, povm_light, iterations=10_000)
    q = np.real(np.diag(rec["rho"]))
    var_k = freq @ k**2 - (freq @ k) ** 2
    nbar_rule = (var_k / G**2 - 1) / 2                                   # Var k = |g|^2 (2 n + 1)
    nbar_se = np.sqrt((freq @ (k - freq @ k) ** 4 - var_k**2) / counts.sum()) / (2 * G**2)
    fits[name] = {"rec": rec, "q": q, "warnings": [(w.category.__name__, str(w.message)) for w in caught],
                  "nbar_rule": nbar_rule, "nbar_se": nbar_se}
    print(f"{name:16s} converged {rec['converged']} after {rec['iterations']:4d} iterations (likelihood gap "
          f"{rec['likelihood_gap']:.0e}): mean n {q @ n_ph:.4f}, sum rule {nbar_rule:.4f} +- {nbar_se:.4f}, true "
          f"{pn[name] @ n_ph:.4f}; g2 {g2_from_pn(q):.4f}, true {g2_from_pn(pn[name]):.4f}")
print(f"{fits['coherent']['warnings'][0][0]} (each fit): {fits['coherent']['warnings'][0][1]}")

# %% [markdown]
# Both routes give $\bar n$ within the counting noise, and the fit gives $g^{(2)}(0)$ within a percent. The fitted
# $p_n$ are another matter. Fit the exact, noise-free spectrum of the squeezed vacuum: the result reproduces it to
# $10^{-8}$, has the right mean and $g^{(2)}(0)$, and is still a different photon-number distribution.

# %%
exact = spectra["squeezed vacuum"] / spectra["squeezed vacuum"].sum()
with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)        # the identifiability warning printed above
    twin = reconstruct_density_matrix(exact, povm_light)
q_twin = np.real(np.diag(twin["rho"]))
tv_twin = 0.5 * np.abs(q_twin - pn["squeezed vacuum"]).sum()
print(f"exact squeezed-vacuum spectrum: reproduced to {twin['misfit']:.0e} (converged {twin['converged']}); mean n "
      f"{q_twin @ n_ph:.4f} and g2 {g2_from_pn(q_twin):.4f} (true {pn['squeezed vacuum'] @ n_ph:.4f} and "
      f"{g2_from_pn(pn['squeezed vacuum']):.4f}); total-variation distance to the true p_n {tv_twin:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
axes[0].bar(n_ph[:13] - 0.2, pn["squeezed vacuum"][:13], width=0.4, label="squeezed vacuum")
axes[0].bar(n_ph[:13] + 0.2, q_twin[:13], width=0.4, label="maximum-likelihood fit")
axes[0].set(xlabel="photon number $n$", ylabel="$p_n$", title="two photon-number distributions ...")
axes[0].legend(fontsize=8)
axes[1].semilogy(k, exact, "o", label="squeezed vacuum")
axes[1].semilogy(k, M @ q_twin / (M @ q_twin).sum(), "x", label="maximum-likelihood fit")
axes[1].set(xlabel="electron energy change $k$", ylabel="$P_k$", title="... with the same electron spectrum", ylim=(1e-12, 1))
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# Each Fock state spreads over many sidebands, so the map $p_n \mapsto P_k$ smooths away structure from one photon
# number to the next; the even-odd oscillation of the squeezed vacuum lies in directions the spectrum does not record.
# What the electron delivers is the mean photon number and the low factorial moments, here to the counting noise of
# $10^6$ electrons, whatever photon-number distribution the fit picks.
#
# ## Checks
#
# The spectrum is linear in $p_n$ (pure states against the response matrix, a coherent state against its Poisson
# mixture); the sum rules $\langle k\rangle = -|g|^2$ and $\mathrm{Var}\,k = |g|^2(2\bar n+1)$ hold for all four states;
# the Bessel deviation falls like $1/\bar n$ and the entanglement falls; the weak-coupling estimate reproduces $g^{(2)}(0)$
# within 3 %; the response matrix has rank 25 of 50; every fit converges and warns that it records 25 of the 50
# photon-number probabilities; the fits and the sum rule give $\bar n$ within four standard errors and the fits give
# $g^{(2)}(0)$ within 2 %; and a distribution far from the squeezed vacuum's reproduces its exact spectrum with the
# same mean and $g^{(2)}(0)$.

# %%
for name, ket in kets.items():
    assert np.max(np.abs(spectrum(pin, ket)[0] - spectra[name])) < 1e-12
assert np.max(np.abs(pin.sideband_probabilities(kets["coherent"]) - M @ poisson_mixture)) < 1e-10
assert not cutoff_notes["coherent"] and not cutoff_notes["Fock |2>"] and "raise n_photon" in cutoff_notes["squeezed vacuum"][0]
assert 30 < not_held[0] < NPH - 1 and pn["squeezed vacuum"][not_held[0]:].sum() < 1e-3
for name, P in spectra.items():
    n_mean = pn[name] @ n_ph
    assert abs(P @ k + G**2) < 1e-4                                   # 1e-4: the squeezed vacuum's photon truncation
    assert abs(P @ k**2 - (P @ k) ** 2 - G**2 * (2 * n_mean + 1)) < 1e-3
assert dev[0] > dev[1] > dev[2] > dev[3] > dev[4] > dev[5]
assert all(0.15 < d * a**2 < 0.25 for d, a in zip(dev[2:], alphas[2:]))
assert ent[0] > ent[-1] and ent[-1] < 0.2
for name, p in pn.items():
    assert abs(g2_est[name] / g2_from_pn(p) - 1) < 0.03
assert np.sum(sv > 1e-10 * sv[0]) == 25
for name, fit in fits.items():
    rec, q, true_n = fit["rec"], fit["q"], pn[name] @ n_ph
    assert rec["converged"] and rec["likelihood_gap"] <= 1e-8 and rec["povm_rank"] == 25
    assert [c for c, _ in fit["warnings"]] == ["UserWarning"] and "25 of the 50 populations" in fit["warnings"][0][1]
    assert abs(q @ n_ph - true_n) < 4 * fit["nbar_se"] and abs(fit["nbar_rule"] - true_n) < 4 * fit["nbar_se"]
    assert abs(g2_from_pn(q) / g2_from_pn(pn[name]) - 1) < 0.02
assert twin["converged"] and twin["misfit"] < 2e-8 and tv_twin > 0.1
assert abs(q_twin @ n_ph - pn["squeezed vacuum"] @ n_ph) < 1e-3
assert abs(g2_from_pn(q_twin) / g2_from_pn(pn["squeezed vacuum"]) - 1) < 1e-3
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Q-PINEM maps the light's photon-number distribution linearly onto the electron spectrum; the optical phase is
#   invisible to an electron that starts in one energy state.
# - All states with the same $\bar n$ share the spectrum's mean $-|g|^2$ and variance $|g|^2(2\bar n+1)$; the statistics
#   show in its shape, and at weak coupling the gain sidebands read the factorial moments, hence $g^{(2)}(0)$.
# - The classical Bessel comb is the limit $\bar n \to \infty$ at fixed $|g|\sqrt{\bar n}$, with a $1/\bar n$ correction
#   and a vanishing electron-light entanglement.
# - The 29 sideband probabilities fix only 25 combinations of the 50 photon-number probabilities. From $10^6$ electrons
#   a maximum-likelihood fit gives $\bar n$ and $g^{(2)}(0)$ to the counting noise, but not $p_n$: different
#   distributions give the same spectrum, and the fit says so.
# - Next: the reverse direction, where the electron's energy loss heralds photons ([8.6](06_electron_heralded_photons.ipynb)). For quantum light from
#   strong-field sources see [chapter 2](../02_quantum_hhg/README.md).
