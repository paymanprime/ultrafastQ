# %% [markdown]
# Strong-field pair generation turns $q$ photons of a pump into two harmonic photons, a signal and an idler, with
# $\omega_s + \omega_i = q\omega_0$. When the pump is a vortex of charge $\ell_p$, orbital angular momentum is conserved
# photon by photon as well:
#
# $$\ell_s + \ell_i = q\,\ell_p ,$$
#
# so the pair lives on a **conservation ridge** in the $(\ell_s, \ell_i)$ plane, the OAM analogue of the energy ridge and
# the high-order generalization of OAM entanglement in down-conversion (Mair et al., Nature 412, 313 (2001)). Along the
# ridge the amplitude falls off with the OAM difference over the **spiral bandwidth** $w$, set by the overlap of the pump
# and detection modes: $c(\ell_s, \ell_i) \propto \delta_{\ell_s+\ell_i,\,q\ell_p}\,e^{-(\ell_s-\ell_i)^2/4w^2}$.
# This notebook explores that state with `ultrafastq.structured_light`: its Schmidt number, a parity effect, heralding,
# and Bell tests in two and more dimensions.
#
# **You will learn**
# - how the joint OAM amplitude, its spiral spectrum and its Schmidt number follow from the ridge and the bandwidth;
# - the parity dichotomy: an odd total $q\ell_p$ can never give a product state;
# - heralding one photon's OAM by detecting the other, and the coincidences seen through imperfect mode sorters;
# - analyzer correlations, CHSH $= 2\sqrt2$ for an OAM Bell pair, postselected qubits of the ridge, and the CGLMP values
#   of higher dimensions;
# - how many OAM modes are entangled: a Schmidt-number witness from coincidences in two mutually unbiased bases, and why
#   the OAM basis alone certifies nothing.
#
# Library modules used: `ultrafastq.structured_light`, `ultrafastq.povm`, `ultrafastq.modes`, `ultrafastq.benchmarks`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The measurement of §3 as a setup: a vortex pump of charge $\ell_p = 1$ (grey: its charge enters as a parameter of
# the pair source) makes signal–idler pairs from $q = 7$ of its photons, drawn with `oam_pair_state` (spiral
# bandwidth $w = 2.5$, OAM grids of ±10 about the ridge), and each photon goes to a mode sorter of efficiency 0.8
# and crosstalk 0.1, drawn with `povm.from_mode_sorter`. The coincidences between their ports are §3's sums; no view
# draws the pair's ridge, which §1's figure shows.

# %%
viz.setup(viz.optics.element("vortex pump, ℓp = 1", glyph="vortex_beam", gives=("driver",)),
          viz.modelled("pair source", by="ultrafastq.structured_light.oam_pair_state", glyph="gas_jet",
                       takes=("driver",), gives=("quantum",), outputs=2, q=7, l_pump=1, spiral_width=2.5),
          [viz.arm(viz.modelled("signal sorter", by="ultrafastq.povm.from_mode_sorter", glyph="slm",
                                takes=("quantum",), gives=("signal",), efficiency=0.8, crosstalk=0.1)),
           viz.arm(viz.modelled("idler sorter", by="ultrafastq.povm.from_mode_sorter", glyph="slm",
                                takes=("quantum",), gives=("signal",), efficiency=0.8, crosstalk=0.1))])

# %% [markdown]
# ## 1. The conservation ridge
#
# `oam_pair_state(q, l_pump, l_max, spiral_width)` returns the normalized joint amplitude on signal and idler grids of
# $2\ell_{\max}+1$ values centred on the ridge, its Schmidt number $K$ (the effective number of OAM modes in the pair),
# the entanglement entropy and the spiral spectrum $P(\ell_s)$. Here $q = 7$ pump photons of charge $\ell_p = 1$.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.structured_light import oam_pair_state

print(f"reference: {get_benchmark('mair2001').paper}")
pair = oam_pair_state(7, 1, l_max=10, spiral_width=2.5)
ls, li, amp = pair["l_grid_s"], pair["l_grid_i"], pair["amplitude"]
Ls, Li = np.meshgrid(ls, li, indexing="ij")
off_ridge = np.sum(np.abs(amp[Ls + Li != pair["conservation_total"]]) ** 2)
print(f"l_s + l_i = {pair['conservation_total']}; weight off the ridge {off_ridge:.1e}; "
      f"Schmidt number K = {pair['schmidt_number']:.4f}; entropy {pair['entropy_bits']:.4f} bits")

fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
axes[0].imshow(np.abs(amp) ** 2, origin="lower", extent=(li[0] - 0.5, li[-1] + 0.5, ls[0] - 0.5, ls[-1] + 0.5), cmap="viridis")
axes[0].set(xlabel=r"idler OAM $\ell_i$", ylabel=r"signal OAM $\ell_s$", title=r"$|c(\ell_s, \ell_i)|^2$: the ridge")
axes[0].grid(False)
axes[1].bar(ls, pair["spiral_spectrum"])
axes[1].set(xlabel=r"signal OAM $\ell_s$", ylabel="probability", title=f"spiral spectrum (K = {pair['schmidt_number']:.2f})")
fig.tight_layout()

# %% [markdown]
# ## 2. The parity dichotomy
#
# Along the ridge the only variable is the difference $d = \ell_s - \ell_i = 2\ell_s - q\ell_p$, which has the parity of
# $q\ell_p$. Since the amplitude is already diagonal in the pairs $(\ell_s, q\ell_p - \ell_s)$, the Schmidt weights are the
# ridge weights $\lambda_d \propto e^{-d^2/2w^2}$, and
#
# $$K = \frac{\left(\sum_d e^{-d^2/2w^2}\right)^2}{\sum_d e^{-d^2/w^2}}, \qquad d \equiv q\ell_p \pmod 2 .$$
#
# For a narrow bandwidth an even total keeps only $d = 0$ (a product state, $K \to 1$), while an odd total keeps the two
# terms $d = \pm 1$ with equal weight: a Bell-like state with $K \to 2$ that no bandwidth can disentangle. For a wide
# bandwidth both approach $K \approx \sqrt{\pi}\,w$.

# %%
def K_closed(total, w, n=60):
    d = np.arange(-n, n + 1)
    d = d[(d - total) % 2 == 0]
    lam = np.exp(-d**2 / (2 * w**2))
    return lam.sum() ** 2 / np.sum(lam**2)


widths = np.linspace(0.1, 5.0, 40)
K_even = np.array([oam_pair_state(5, 2, l_max=30, spiral_width=w)["schmidt_number"] for w in widths])   # q l_p = 10
K_odd = np.array([oam_pair_state(5, 1, l_max=30, spiral_width=w)["schmidt_number"] for w in widths])    # q l_p = 5
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.plot(widths, K_even, "o", ms=4, label=r"even $q\ell_p = 10$")
ax.plot(widths, K_odd, "s", ms=4, label=r"odd $q\ell_p = 5$")
ax.plot(widths, [K_closed(10, w) for w in widths], "k:", lw=1, label="closed form")
ax.plot(widths, [K_closed(5, w) for w in widths], "k:", lw=1)
ax.plot(widths, np.sqrt(np.pi) * widths, "--", lw=1, color="grey", label=r"$\sqrt{\pi}\,w$")
ax.set(xlabel="spiral bandwidth $w$", ylabel="Schmidt number $K$", ylim=(0, 9.5), title="Parity dichotomy of OAM pairs")
ax.legend(fontsize=8)
fig.tight_layout()
print(f"narrowest width {widths[0]}: K = {K_even[0]:.6f} (even), {K_odd[0]:.6f} (odd)")

# %% [markdown]
# ## 3. Heralding, and coincidences through mode sorters
#
# Detecting the idler with OAM $\ell_i$ fixes the signal to $\ell_s = q\ell_p - \ell_i$ with certainty
# (`heralded_oam_state`), with the probability $|c(q\ell_p - \ell_i, \ell_i)|^2$ of that idler outcome. Without the
# herald, the signal alone is mixed, with purity $1/K$.
#
# Real OAM detection uses mode sorters with finite efficiency and crosstalk. `povm.from_mode_sorter(ports, efficiency,
# crosstalk)` models one: its ports are the sorter's own modes (`modes.oam_spec` gives OAM modes), a photon in port mode
# $j$ is detected in port $j$ with probability $\eta(1 - \epsilon) + \eta\epsilon/n$ and in any other port with
# $\eta\epsilon/n$. With one sorter on each photon the coincidence matrix blurs the ridge; the fraction of detected
# pairs found on the ridge is $[(1-\epsilon) + \epsilon/n]^2 + (n-1)(\epsilon/n)^2$.

# %%
from ultrafastq.modes import oam_spec
from ultrafastq.povm import from_mode_sorter
from ultrafastq.structured_light import heralded_oam_state

her = heralded_oam_state(pair, herald_l_i=2)
lam = np.linalg.svd(amp, compute_uv=False) ** 2
print(f"herald l_i = 2: signal l_s = {ls[np.argmax(her['p_ls'])]} with probability {her['p_ls'].max():.12f} "
      f"(expected {her['l_s_expected']}); herald probability {her['herald_probability']:.4f}")
print(f"unheralded source purity {her['source_purity']:.4f} = 1/K; purity of the signal's reduced state {np.sum(lam**2):.4f}")

omega_h = 7 * 0.057                                   # the pair's centre frequency (a.u.); labels only
eta, eps = 0.8, 0.1
sorter_s = from_mode_sorter(oam_spec(ls.tolist(), omega_h / 2), efficiency=eta, crosstalk=eps)
sorter_i = from_mode_sorter(oam_spec(li.tolist(), omega_h / 2), efficiency=eta, crosstalk=eps)
n = ls.size
Ps = np.array([sorter_s.kernel(np.eye(n)[j]) for j in range(n)])     # Ps[j, a]: signal mode j detected in port a
Pi = np.array([sorter_i.kernel(np.eye(n)[k]) for k in range(n)])
C = Ps.T @ np.abs(amp) ** 2 @ Pi                                     # coincidence matrix over (signal port, idler port)
on_ridge = C[(Ls + Li) == pair["conservation_total"]].sum() / C.sum()
ridge_closed = ((1 - eps) + eps / n) ** 2 + (n - 1) * (eps / n) ** 2
print(f"sorters with efficiency {eta} and crosstalk {eps}: coincidence probability {C.sum():.3f} (= eta^2), "
      f"fraction on the ridge {on_ridge:.4f} (closed form {ridge_closed:.4f})")

# %% [markdown]
# ## 4. A Bell test with OAM qubits
#
# In the two-dimensional subspace $\{|\ell\rangle, |-\ell\rangle\}$ of each photon, the pair
# $(|\ell, -\ell\rangle + |-\ell, \ell\rangle)/\sqrt2$ (`oam_bell_state`) is a maximally entangled qubit pair. Analyzers
# that project onto $(|\ell\rangle \pm e^{i\theta}|-\ell\rangle)/\sqrt2$ (fork holograms in practice) give the correlation
# $E(\theta_a, \theta_b) = P_{++} + P_{--} - P_{+-} - P_{-+} = \cos(\theta_a - \theta_b)$
# (`oam_analyzer_correlation`). The CHSH combination $S = E(a,b) - E(a,b') + E(a',b) + E(a',b')$ reaches Tsirelson's
# bound $2\sqrt2$ at the angles $(0, \pi/2, \pi/4, 3\pi/4)$ (`chsh_value`), above the local-realist bound 2.

# %%
from ultrafastq.structured_light import chsh_value, oam_analyzer_correlation, oam_bell_state

bell = oam_bell_state(1)
print(f"Bell pair: entropy {bell['entropy_bits']:.3f} bit, log-negativity {bell['log_negativity']:.3f}; "
      f"CHSH S = {chsh_value(bell['amplitude']):.6f} (2 sqrt 2 = {2 * np.sqrt(2):.6f})")
theta = np.linspace(0, 2 * np.pi, 121)
fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
for ta in (0.0, np.pi / 4, np.pi / 2):
    axes[0].plot(theta, [oam_analyzer_correlation(bell["amplitude"], ta, tb) for tb in theta],
                 label=rf"$\theta_a = {ta / np.pi:.2f}\pi$")
axes[0].set(xlabel=r"$\theta_b$", ylabel=r"$E(\theta_a, \theta_b)$", title="Analyzer correlations")
axes[0].legend(fontsize=8)
shift = np.linspace(-np.pi / 2, np.pi / 2, 61)
S_scan = [chsh_value(bell["amplitude"], (0.0, np.pi / 2, np.pi / 4 + s, 3 * np.pi / 4 + s)) for s in shift]
axes[1].plot(shift / np.pi, S_scan)
axes[1].axhline(2, color="k", ls=":", label="local realism")
axes[1].axhline(2 * np.sqrt(2), color="tab:red", ls="--", label=r"Tsirelson $2\sqrt{2}$")
axes[1].set(xlabel=r"rotation of Bob's settings ($\pi$)", ylabel="CHSH S", title="CHSH against Bob's settings")
axes[1].legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Qubits postselected from the ridge
#
# Any two ridge pairs $(\ell_1, L - \ell_1)$ and $(\ell_2, L - \ell_2)$, with $L = q\ell_p$, form a qubit pair: keep only
# events with the signal in $\{\ell_1, \ell_2\}$ and the idler in $\{L - \ell_2, L - \ell_1\}$. In the analyzers'
# convention (rows the signal values, columns the idler values in that order) the ridge puts the two amplitudes on the
# anti-diagonal. With amplitudes $\cos\vartheta$ and $\sin\vartheta$ the correlation is $\sin 2\vartheta\cos(\theta_a -
# \theta_b)$ and $S = 2\sqrt2\,\sin 2\vartheta$: pairs placed symmetrically about the ridge centre are balanced and reach
# $2\sqrt2$; unbalanced ones violate the bound less, or not at all.

# %%
L0 = pair["conservation_total"]


def ridge_qubits(pair, l1, l2):
    """The 2 x 2 amplitude of the postselected subspace, normalized, in the analyzers' convention."""
    s_idx = [int(np.flatnonzero(pair["l_grid_s"] == l)[0]) for l in (l1, l2)]
    i_idx = [int(np.flatnonzero(pair["l_grid_i"] == pair["conservation_total"] - l)[0]) for l in (l2, l1)]
    sub = pair["amplitude"][np.ix_(s_idx, i_idx)]
    return sub / np.linalg.norm(sub)


print(f"{'signal pair':>12s} {'idler pair':>12s} {'S':>8s} {'2 sqrt2 sin 2theta':>19s}")
postselected = {}
for l1, l2 in ((3, 4), (2, 5), (2, 4), (1, 4), (-1, 4), (-3, 4)):
    sub = ridge_qubits(pair, l1, l2)
    vt = np.arctan2(abs(sub[1, 0]), abs(sub[0, 1]))
    postselected[(l1, l2)] = (chsh_value(sub), 2 * np.sqrt(2) * np.sin(2 * vt))
    print(f"{str((l1, l2)):>12s} {str((L0 - l2, L0 - l1)):>12s} {postselected[(l1, l2)][0]:8.4f} {postselected[(l1, l2)][1]:19.4f}")

# %% [markdown]
# ## 6. Higher dimensions: CGLMP
#
# The Collins-Gisin-Linden-Massar-Popescu inequality generalizes CHSH to $d$ outcomes, with the same local bound 2.
# `cglmp_value` takes a $d \times d$ amplitude in the form $\sum_j c_j |j\rangle|j\rangle$ (each signal value paired with
# the idler value of the same index; note the difference from the CHSH convention above) and uses the settings that are
# optimal for the maximally entangled state: $I_2 = 2\sqrt2$, $I_3 = 2.8729$, $I_4 = 2.8962$ (Dada et al., Nat. Phys. 7,
# 677 (2011), measured these with OAM photons; the validation record `dada2011` holds them). The central $d$ ridge pairs of
# the harmonic pair state are close to maximally entangled when the spiral bandwidth is wide.

# %%
from ultrafastq.structured_light import cglmp_value

print(f"reference: {get_benchmark('dada2011').paper}")
cglmp = {}
for d in (2, 3, 4, 5):
    signals = np.arange(L0 // 2 - (d - 1) // 2, L0 // 2 - (d - 1) // 2 + d)
    s_idx = [int(np.flatnonzero(ls == s)[0]) for s in signals]
    i_idx = [int(np.flatnonzero(li == L0 - s)[0]) for s in signals]
    block = amp[np.ix_(s_idx, i_idx)]                       # diagonal: signal j with idler L0 - j
    cglmp[d] = (cglmp_value(block)["I_d"], cglmp_value(np.eye(d))["I_d"])
    print(f"d = {d}: signals {signals.tolist()}: I_d = {cglmp[d][0]:.4f} (maximally entangled {cglmp[d][1]:.4f}; local bound 2)")

# %% [markdown]
# ## 7. How many modes are entangled? A Schmidt-number witness
#
# A state whose Schmidt number is $k$ (at most $k$ Schmidt terms) has a fidelity of at most $k/d$ with the maximally
# entangled state $|\Phi_d\rangle = \sum_j |j, j\rangle/\sqrt d$, so a fidelity $F > k/d$ certifies at least $k + 1$
# entangled modes (Bavaresco et al., Nat. Phys. 14, 1032 (2018)). `certified_dimension` bounds $F$ from coincidences in
# two mutually unbiased bases: the OAM basis, $P(m, n)$, and the Fourier bases
# $|\tilde j\rangle = \sum_m e^{2\pi i jm/d}|m\rangle/\sqrt d$ for the signal and their conjugates for the idler,
# $\tilde P(j, j')$:
#
# $$F \ge \sum_j \tilde P(j, j) - \frac1d\sum_{k=1}^{d-1}\Big[\sum_l \sqrt{P(l + k, l)}\Big]^2 .$$
#
# OAM-basis coincidences alone certify nothing, however sharp the ridge: the classical mixture
# $\sum_{m,n} P(m,n)\,|m,n\rangle\langle m,n|$ reproduces them, so without `fourier_coincidences` the function returns a
# Schmidt number of 1 and `certifiable` False. Below, the central $d$ ridge pairs of section 6 (normalized, signal $j$
# paired with idler $L - j$ at the same index), their Fourier-basis coincidences computed from the amplitude, the same
# state mixed with 30 % white noise, and the separable mixture that has the OAM coincidences of $|\Phi_d\rangle$.

# %%
from ultrafastq.structured_light import certified_dimension, schmidt_number_from_amplitude


def fourier_basis(d):
    """Columns |j~> = sum_m exp(2 pi i j m / d) |m> / sqrt(d)."""
    m = np.arange(d)
    return np.exp(2j * np.pi * np.outer(m, m) / d) / np.sqrt(d)


witness = {}
print(f"{'d':>2s} {'K':>6s} {'F':>7s} {'OAM only':>9s} {'two bases':>10s} {'F bound':>8s} {'30 % noise':>11s}")
for d in (2, 3, 4, 5, 6):
    signals = np.arange(L0 // 2 - (d - 1) // 2, L0 // 2 - (d - 1) // 2 + d)
    block = amp[np.ix_([int(np.flatnonzero(ls == sg)[0]) for sg in signals],
                       [int(np.flatnonzero(li == L0 - sg)[0]) for sg in signals])]
    block = block / np.linalg.norm(block)
    W = fourier_basis(d)
    P_oam, P_four = np.abs(block) ** 2, np.abs(W.conj().T @ block @ W) ** 2
    noisy = (0.7 * P_oam + 0.3 / d**2, 0.7 * P_four + 0.3 / d**2)
    witness[d] = dict(K=schmidt_number_from_amplitude(block), F=abs(np.trace(block)) ** 2 / d,
                      oam=certified_dimension(P_oam), both=certified_dimension(P_oam, fourier_coincidences=P_four),
                      noisy=certified_dimension(noisy[0], fourier_coincidences=noisy[1]))
    w = witness[d]
    print(f"{d:2d} {w['K']:6.3f} {w['F']:7.4f} {w['oam']['certified_schmidt_number']:9d} "
          f"{w['both']['certified_schmidt_number']:10d} {w['both']['fidelity_lower_bound']:8.4f} "
          f"{w['noisy']['certified_schmidt_number']:11d}")
print(f"OAM basis only: certifiable = {witness[4]['oam']['certifiable']} ({witness[4]['oam']['note']})")
separable = certified_dimension(np.eye(4) / 4, fourier_coincidences=np.ones((4, 4)) / 16)
print(f"separable mixture with the OAM coincidences of Phi_4: F bound {separable['fidelity_lower_bound']:.4f} = 1/d, "
      f"certified Schmidt number {separable['certified_schmidt_number']}")

# %% [markdown]
# For these pure ridge states the bound is the fidelity itself, and the witness certifies all $d$ terms: the certified
# number counts Schmidt terms, six for the six-pair block, more than its effective number $K = 1/\sum\lambda^2 = 4.3$.
# Noise lowers the bound and the certified number; the separable mixture gives exactly $F \ge 1/d$ and certifies nothing.
#
# ## Checks
#
# No weight off the ridge (record `mair2001`); the Schmidt number against the closed form at every width, with the
# parity limits 1 and 2 and the wide-band $\sqrt\pi w$; heralding with certainty and purity $1/K$; the sorter's ridge
# fraction against its closed form; $E = \cos(\theta_a - \theta_b)$ and $S = 2\sqrt2$; the postselected $S$ against
# $2\sqrt2\sin2\vartheta$; the CGLMP values of the maximally entangled states and violations by the ridge blocks; the
# witness: nothing certified from the OAM basis alone, the bound equal to the fidelity and $d$ certified for the pure
# blocks, fewer with noise, and nothing for the separable mixture.

# %%
assert off_ridge == 0.0 and pair["schmidt_number"] > 1.5
assert np.allclose(K_even, [K_closed(10, w) for w in widths], rtol=1e-9)
assert np.allclose(K_odd, [K_closed(5, w) for w in widths], rtol=1e-9)
assert abs(K_even[0] - 1) < 1e-9 and abs(K_odd[0] - 2) < 1e-9
assert abs(K_even[-1] / (np.sqrt(np.pi) * widths[-1]) - 1) < 1e-6 and abs(K_odd[-1] / (np.sqrt(np.pi) * widths[-1]) - 1) < 1e-6
assert abs(her["p_ls"].max() - 1) < 1e-12 and ls[np.argmax(her["p_ls"])] == L0 - 2
assert abs(her["source_purity"] - 1 / pair["schmidt_number"]) < 1e-12 and abs(np.sum(lam**2) - her["source_purity"]) < 1e-12
assert abs(C.sum() - eta**2) < 1e-12 and abs(on_ridge - ridge_closed) < 1e-12
for ta in (0.0, 0.7):
    for tb in (0.3, 2.0):
        assert abs(oam_analyzer_correlation(bell["amplitude"], ta, tb) - np.cos(ta - tb)) < 1e-12
assert abs(chsh_value(bell["amplitude"]) - 2 * np.sqrt(2)) < 1e-12 and max(S_scan) <= 2 * np.sqrt(2) + 1e-12
assert all(abs(s - c) < 1e-12 for s, c in postselected.values())
assert abs(postselected[(3, 4)][0] - 2 * np.sqrt(2)) < 1e-12 and postselected[(-3, 4)][0] < 2
assert abs(cglmp[2][1] - 2 * np.sqrt(2)) < 1e-9 and abs(cglmp[3][1] - 2.8729) < 2e-4 and abs(cglmp[4][1] - 2.8962) < 2e-4
assert all(cglmp[d][0] > 2 for d in (2, 3, 4))
for d, w in witness.items():
    assert w["oam"]["certified_schmidt_number"] == 1 and not w["oam"]["certifiable"] and w["oam"]["fidelity_lower_bound"] <= 1 / d
    assert abs(w["both"]["fidelity_lower_bound"] - w["F"]) < 1e-12 and w["both"]["certified_schmidt_number"] == d
    assert w["noisy"]["fidelity_lower_bound"] < w["F"] and w["noisy"]["certified_schmidt_number"] <= d
assert witness[6]["both"]["certified_schmidt_number"] > witness[6]["K"] and witness[6]["noisy"]["certified_schmidt_number"] < 6
assert abs(separable["fidelity_lower_bound"] - 0.25) < 1e-12 and separable["certified_schmidt_number"] == 1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - OAM conservation confines harmonic pairs to the ridge $\ell_s + \ell_i = q\ell_p$; the spiral bandwidth sets the
#   Schmidt number, $K \approx \sqrt\pi\,w$ for wide bandwidths.
# - An odd $q\ell_p$ keeps at least two Schmidt modes ($K \ge 2$): the parity dichotomy.
# - Detecting one photon heralds the other's OAM with certainty; mode-sorter crosstalk blurs the ridge in a computable
#   way.
# - The $\{\ell, -\ell\}$ Bell pair reaches $S = 2\sqrt2$; postselected ridge qubits give $2\sqrt2\sin2\vartheta$; the
#   central ridge blocks violate the CGLMP inequalities of 3 and 4 dimensions.
# - `certified_dimension` certifies the number of entangled OAM modes from coincidences in the OAM and Fourier bases;
#   the OAM basis alone cannot, since a classical mixture reproduces any OAM coincidence matrix.
# - Next: frequency and OAM entanglement together ([9.9](09_hyperentanglement.ipynb)). The Bell test of the photoelectron
#   and ion of argon is in [chapter 10](../10_atoms_and_molecules/README.md).
