# %% [markdown]
# A **vortex beam** has a phase that winds around its axis, $u(r, \phi) \propto e^{i\ell\phi}$, and each of its photons
# carries orbital angular momentum (OAM) $\ell\hbar$. Laguerre-Gauss modes $\mathrm{LG}_{p,\ell}$ are the standard basis
# of such beams. In high-harmonic generation the $q$-th harmonic of a vortex driver inherits $q$ times the phase winding,
# so it carries $\ell_q = q\ell$: OAM is conserved photon by photon, as the $q$ absorbed photons each bring $\ell$
# (Hernández-García et al., Phys. Rev. Lett. 111, 083602 (2013); Gariepy et al., Phys. Rev. Lett. 113, 153901 (2014)).
# Drivers made of several vortices give OAM combs, and time-delayed vortices give harmonics whose OAM changes during
# the pulse (Rego et al., Science 364, eaaw9486 (2019)).
#
# **You will learn**
# - how to evaluate Laguerre-Gauss modes and check their orthonormality;
# - why the OAM of a harmonic is set by the phase of the driver alone, whatever its intensity law;
# - how a superposition of vortices produces an OAM comb, and how the photon statistics of a quantum driver mode
#   reshape it;
# - the self-torque of harmonics driven by two time-delayed vortices.
#
# Library modules used: `ultrafastq.structured_light`, `ultrafastq.gaussian_multimode`, `ultrafastq.modes`,
# `ultrafastq.benchmarks`, `ultrafastq.viz`.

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
# The experiment of §4 as a setup: a bright coherent vortex of charge $\ell = +1$ ($\bar n = 36$) and a mode
# $\ell = -1$ of $\bar n = 9$ in squeezed vacuum (coherent, in §4's comparison) drive a gas whose third harmonic
# carries an OAM comb, analysed by its OAM. The two modes are drawn with the functions that make their states,
# `coherent_vortex_state` and `squeezer_symplectic`, the gas with `harmonic_oam_spectrum`; the analysis is grey: it
# is the notebook's own Fourier transform in $\phi$, not a library model.

# %%
viz.setup((viz.modelled("ℓ = +1 vortex", by="ultrafastq.structured_light.coherent_vortex_state", glyph="vortex_beam",
                        gives=("driver",), l=1, mean_photon_number=36),
           viz.modelled("ℓ = −1 mode", by="ultrafastq.gaussian_multimode.squeezer_symplectic", glyph="vortex_beam",
                        gives=("quantum",), l=-1, mean_photon_number=9, state="squeezed vacuum")),
          viz.modelled("gas", by="ultrafastq.structured_light.harmonic_oam_spectrum", glyph="gas_jet",
                       takes=("driver", "quantum"), gives=("harmonic",), q=3, l_modes="(+1, −1)"),
          viz.optics.element("OAM analysis", glyph="slm", takes=("harmonic",)))

# %% [markdown]
# ## 1. Laguerre-Gauss modes
#
# `structured_light.lg_mode(r, phi, p, l, w0)` evaluates the normalized $\mathrm{LG}_{p,\ell}$ mode at the waist,
# $|\ell|$ setting the phase winding and $p$ the number of radial nodes. On a polar grid
# (radius in units of the waist $w_0$) the Gram matrix of ten modes is the identity within the quadrature error.

# %%
from ultrafastq.structured_light import lg_mode

r = np.linspace(0.0, 5.0, 500)
phi = np.linspace(0.0, 2 * np.pi, 256, endpoint=False)
R, P = np.meshgrid(r, phi, indexing="ij")
dA = R * (r[1] - r[0]) * (phi[1] - phi[0])                 # area element r dr dphi
labels = [(p, l) for p in (0, 1) for l in (-2, -1, 0, 1, 2)]
modes = {pl: lg_mode(R, P, *pl) for pl in labels}
gram = np.array([[np.sum(np.conj(modes[a]) * modes[b] * dA) for b in labels] for a in labels])
gram_error = np.abs(gram - np.eye(len(labels))).max()
print(f"Gram matrix of {len(labels)} LG modes: largest deviation from the identity {gram_error:.1e}")

fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.2))
xs = np.linspace(-2.5, 2.5, 251)                        # a Cartesian grid for the pictures
XX, YY = np.meshgrid(xs, xs, indexing="xy")
for col, pl in enumerate([(0, 1), (0, 2), (1, 1)]):
    u = lg_mode(np.hypot(XX, YY), np.arctan2(YY, XX), *pl)
    extent = (xs[0], xs[-1], xs[0], xs[-1])
    axes[0, col].imshow(np.abs(u) ** 2, origin="lower", extent=extent, cmap="magma")
    axes[1, col].imshow(np.angle(u), origin="lower", extent=extent, cmap="twilight")
    axes[0, col].set_title(f"LG$_{{{pl[0]},{pl[1]}}}$ intensity", fontsize=9)
    axes[1, col].set_title("phase", fontsize=9)
    for ax in axes[:, col]:
        ax.set(xticks=[], yticks=[])
        ax.grid(False)
fig.tight_layout()

# %% [markdown]
# ## 2. The OAM of a harmonic is set by the phase
#
# A strong-field response is not a power of the field, but at each point of the focus the $q$-th harmonic dipole has
# the phase $q\arg u$ of the driver times $q$, plus phases that depend on the local intensity only (the intensity
# dependent dipole phase), which do not wind around the axis. Below, two model responses are decomposed by a Fourier
# transform in $\phi$: the perturbative $u^q$ and a non-perturbative one, $|u|^4 e^{iq\arg u}$ times an intensity
# dependent phase. Both carry exactly $\ell_q = q\ell$ (`vortex_hhg_oam`); only their radial profiles differ.

# %%
from ultrafastq.structured_light import vortex_hhg_oam


def oam_content(field):
    """Power in each azimuthal order l: the phi-Fourier transform integrated over r dr."""
    c = np.fft.fft(field, axis=1) / field.shape[1]
    power = np.sum(np.abs(c) ** 2 * R, axis=0)
    ells = np.fft.fftfreq(field.shape[1], 1.0 / field.shape[1]).astype(int)
    return ells, power / power.sum()


u1 = modes[(0, 1)]
for q in (3, 5, 7):
    responses = {"u^q": u1**q,
                 "|u|^4 exp(iq arg u) exp(i 5|u|^2)": np.abs(u1) ** 4 * np.exp(1j * q * np.angle(u1) + 5j * np.abs(u1) ** 2)}
    for name, d in responses.items():
        ells, pw = oam_content(d)
        print(f"q = {q}, response {name:34s}: OAM {ells[np.argmax(pw)]:+d} carries {pw.max():.12f} of the power "
              f"(vortex_hhg_oam: {vortex_hhg_oam(q, 1):+d})")

# %% [markdown]
# The rule of this section and the comb of §4 as the `oam_conservation` view draws them: one $\ell = +1$ vortex
# hands H3, H5 and H7 the charges 3, 5 and 7; with the second mode $\ell = -1$ of §4 ($\bar n_2 = 9$, squeezed
# vacuum beside a coherent mode of the same $\bar n_2$) the comb of H3 is weighed with the normally ordered moments
# of the driver's state, exact by Wick's theorem. §4 averages over Wigner samples instead, and shows the vacuum
# noise they add to the far sideband.

# %%
viz.mechanism(name="oam_conservation", l_modes=(1, -1), q=3, n1=36.0, n2=9.0, second="bsv", orders=(3, 5, 7))

# %% [markdown]
# ## 3. OAM combs from superposed vortices
#
# A driver made of two vortices of the same frequency, $\alpha_1 u_{\ell_1} + \alpha_2 u_{\ell_2}$, gives a harmonic
# whose photon partitions $(n_1, n_2)$, $n_1 + n_2 = q$, carry $L = n_1\ell_1 + n_2\ell_2$ (`two_color_oam` gives the
# same sum for two colours). `harmonic_oam_spectrum(state, l_modes, q)` takes the driver's quantum state over the modes
# as a multimode Gaussian state and returns the weights of these partitions, averaged over Wigner samples of the mode
# amplitudes: each sample is a classical vortex superposition, and for two modes of equal $|\ell|$ its partitions have
# the weights $|\binom{q}{n_1}\alpha_1^{n_1}\alpha_2^{n_2}|^2$ (for modes of unequal $|\ell|$ the partitions also carry
# the norms of their radial profiles, and with three or more modes partitions of equal $L$ interfere; the function
# returns the power of the harmonic field in each azimuthal order in every case). For bright coherent modes of
# $\ell = \pm 1$ the result is the squared-binomial comb: a balanced pair gives $P \propto \binom{q}{k}^2$ over
# $L = q - 2k$.

# %%
from math import comb

from ultrafastq.structured_light import coherent_vortex_state, harmonic_oam_spectrum, two_color_oam

rng = np.random.default_rng(7)
single = harmonic_oam_spectrum(coherent_vortex_state([30.0]), [2], 5, n_samples=2000, rng=rng)
print(f"one coherent l = 2 vortex, q = 5: L = {single['L'].tolist()}, P = {single['P'].tolist()}")
q = 5
pair = harmonic_oam_spectrum(coherent_vortex_state([30.0, 30.0]), [1, -1], q, n_samples=20000, rng=rng)
squared_binomial = np.array([comb(q, k) ** 2 for k in range(q + 1)])[::-1] / comb(2 * q, q)
print("balanced l = +1/-1 pair, q = 5:")
for L, p_lib, p_bin in zip(pair["L"], pair["P"], squared_binomial):
    k = (q - L) // 2
    print(f"  L = {L:+d} = two_color_oam({q - k}, {k}, 1, -1) = {two_color_oam(q - k, k, 1, -1):+d}: "
          f"P = {p_lib:.4f} (squared binomial {p_bin:.4f})")

# %% [markdown]
# ## 4. The photon statistics of a driver mode reshape the comb
#
# Now the second vortex is a quantum mode: a bright coherent $\ell = +1$ mode ($\bar n_1 = 36$) with an $\ell = -1$ mode of
# mean photon number $\bar n_2 = 9$, either coherent or squeezed vacuum (bright squeezed vacuum, BSV, built with
# `gaussian_multimode.squeezer_symplectic`). The partition with $k$ photons from the second mode is weighted by
# $\langle|\alpha_2|^{2k}\rangle$, which for BSV grows as $(2k-1)!!\,\bar n_2^k$ against $\bar n_2^k$ for coherent light:
# the super-Poissonian mode spreads the comb towards negative $L$.
#
# The Wigner average is a Gaussian integral, so it can also be done exactly by Gauss-Hermite quadrature over each
# mode's quadratures (the modes are independent here). The two routes must agree within the sampling error. Wigner
# samples carry the symmetric-order half photon of vacuum noise per mode; it raises the high moments of the dimmer
# mode noticeably here, which is why the BSV enhancement of the far sideband stays below the bright-limit factor
# $(2k-1)!! = 15$.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState, squeezer_symplectic

r_sq = np.arcsinh(3.0)                                 # sinh^2 r = 9 photons
states = {"coherent l = -1 mode": coherent_vortex_state([6.0, 3.0]),
          "BSV l = -1 mode": MultimodeGaussianState.vacuum(2).apply_symplectic(squeezer_symplectic([0.0, r_sq])).displace([6.0, 0.0])}
nodes, weights = np.polynomial.hermite_e.hermegauss(24)
weights = weights / weights.sum()


def wigner_moment(state, mode, k):
    """<|alpha|^(2k)> over the Wigner function of one mode (independent modes, diagonal covariance)."""
    mx, mp = state.mean[2 * mode], state.mean[2 * mode + 1]
    sx, sp = np.sqrt(state.cov[2 * mode, 2 * mode]), np.sqrt(state.cov[2 * mode + 1, 2 * mode + 1])
    X, Pq = np.meshgrid(mx + sx * nodes, mp + sp * nodes, indexing="ij")
    return float(np.sum(np.outer(weights, weights) * ((X**2 + Pq**2) / 2) ** k))


q = 3
combs = {}
for name, st in states.items():
    lib = harmonic_oam_spectrum(st, [1, -1], q, n_samples=400_000, rng=np.random.default_rng(11))
    w = np.array([comb(q, k) ** 2 * wigner_moment(st, 0, q - k) * wigner_moment(st, 1, k) for k in range(q + 1)])
    exact = (w / w.sum())[::-1]                       # ordered by L = q - 2k, ascending
    combs[name] = (lib, exact)
    print(f"{name}: mean photon numbers {np.round(st.mean_photon_numbers(), 2).tolist()}, OAM spread "
          f"(variance of L) {lib['var_L']:.3f}")
    for L, a_, b_ in zip(lib["L"], lib["P"], exact):
        print(f"   L = {L:+d}: sampled {a_:.5f}, quadrature {b_:.5f}")
far = combs["BSV l = -1 mode"][1][0] / combs["coherent l = -1 mode"][1][0]
print(f"far sideband L = -3 (all three photons from the second mode): {far:.1f} times stronger with BSV")

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.4))
for (name, (lib, exact)), dx in zip(combs.items(), (-0.15, 0.15)):
    ax.bar(lib["L"] + dx, lib["P"], width=0.3, label=name)
ax.set(yscale="log", xlabel="harmonic OAM $L$", ylabel="weight", xticks=[-3, -1, 1, 3],
       title=f"OAM comb of H{q}: bright $\\ell=+1$ vortex with an $\\ell=-1$ quantum mode")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 5. Time-varying OAM: the self-torque of light
#
# Two vortices of charges $\ell_1$ and $\ell_2$, delayed with respect to each other, drive the harmonic first with mostly
# $\ell_1$, then with mostly $\ell_2$. Its OAM follows the instantaneous mixture of the two field amplitudes,
# $\ell_q(t) = q[(1 - \eta)\ell_1 + \eta\ell_2]$ with $\eta(t) = U_2(t)/[U_1(t) + U_2(t)]$ (Eq. 2 of Rego et al.), and
# rises from $q\ell_1$ to $q\ell_2$: the self-torque of light they observed. The amplitudes, not the intensities, weigh
# the two charges because the harmonic field is a power of the driving field: the comb of §3 for two vortices with
# the amplitudes of an instant has this mean within $0.3\,|\ell_2 - \ell_1|$ (the dots below, for $\ell = \pm 1$).
# `self_torque` takes Gaussian pulses, $I_j(t) = e^{-(t \pm t_d/2)^2/\tau^2}$ and $U_j = \sqrt{I_j}$, with times in
# units of $\tau$; the slope at the crossing is $q(\ell_2 - \ell_1)\,t_d/(4\tau^2)$.

# %%
from ultrafastq.benchmarks import get_benchmark
from ultrafastq.structured_light import self_torque

print(f"reference: {get_benchmark('rego2019').paper} (doi {get_benchmark('rego2019').doi})")
fig, ax = plt.subplots(figsize=(6.0, 3.4))
torques = {}
t_grid = np.linspace(-6.0, 6.0, 1201)
for (l1, l2) in ((1, 2), (2, 1), (2, 2), (1, -1)):
    st = self_torque(17, l1, l2, delay=1.0, t=t_grid)
    torques[(l1, l2)] = st
    ax.plot(st["t"], st["oam"], label=rf"$\ell_1 = {l1}$, $\ell_2 = {l2}$: torque {st['self_torque']:+.2f}")
# the mean OAM of the comb of H17 for two coherent vortices l = +1, -1 with the amplitudes of the pulses at time t
t_dots = np.linspace(-4.0, 4.0, 17)
comb_mean = np.array([harmonic_oam_spectrum(coherent_vortex_state([20.0 * np.exp(-0.5 * (t + 0.5) ** 2),
                                                                    20.0 * np.exp(-0.5 * (t - 0.5) ** 2)]),
                                            [1, -1], 17, ordering="normal")["mean_L"] for t in t_dots])
law_at_dots = self_torque(17, 1, -1, delay=1.0, t=t_dots)["oam"]
ax.plot(t_dots, comb_mean, "k.", ms=4, label=r"mean of the comb, $\ell = \pm 1$")
print(f"comb mean against the law for l = +1, -1: largest difference {np.abs(comb_mean - law_at_dots).max():.3f} "
      f"(0.3 |l2 - l1| = 0.6)")
ax.set(xlabel="time (pulse durations)", ylabel=r"OAM of H17, $\ell_{17}(t)$",
       title="Two delayed vortices (delay = one duration)")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# Orthonormal LG modes; the harmonic OAM $q\ell$ for both responses; a single vortex gives a single OAM value and the
# balanced pair the squared-binomial comb; the two routes to the quantum comb agree within 3 % (relative, on lines above
# $10^{-3}$; the far BSV line has a sampling error of about 1 %) and the BSV mode spreads the comb; the self-torque runs
# from $q\ell_1$ to $q\ell_2$, has the slope $q(\ell_2 - \ell_1)t_d/(4\tau^2)$ at the crossing, changes sign with
# $\ell_1 \leftrightarrow \ell_2$, vanishes for equal charges and follows the mean of the harmonic's own comb (the
# checks of the validation record `rego2019`).

# %%
assert gram_error < 1e-3
for q_ in (3, 5, 7):
    for d in (u1**q_, np.abs(u1) ** 4 * np.exp(1j * q_ * np.angle(u1) + 5j * np.abs(u1) ** 2)):
        ells, pw = oam_content(d)
        assert ells[np.argmax(pw)] == vortex_hhg_oam(q_, 1) and pw.max() > 1 - 1e-10
assert single["L"].tolist() == [10] and np.isclose(single["P"][0], 1.0)
assert np.allclose(pair["P"], squared_binomial, rtol=0.02)
for lib, exact in combs.values():
    big = exact > 1e-3
    assert np.allclose(lib["P"][big], exact[big], rtol=0.03)
assert combs["BSV l = -1 mode"][0]["var_L"] > combs["coherent l = -1 mode"][0]["var_L"] and far > 4
st = torques[(1, 2)]
assert abs(st["oam_early"] - 17) < 0.5 and abs(st["oam_late"] - 34) < 0.5
assert st["self_torque"] > 0 and np.isclose(st["self_torque"], -torques[(2, 1)]["self_torque"])
assert np.isclose(st["self_torque"], 17 * (2 - 1) * 1.0 / 4, rtol=1e-3)
assert np.abs(comb_mean - law_at_dots).max() < 0.6
assert abs(torques[(2, 2)]["self_torque"]) < 1e-9 and np.allclose(torques[(2, 2)]["oam"], 34)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `lg_mode` gives the Laguerre-Gauss basis; the $q$-th harmonic of an $\ell$ vortex carries $q\ell$ because its phase
#   winds $q$ times, whatever the intensity law of the response.
# - Superposed vortices give OAM combs over the photon partitions; `harmonic_oam_spectrum` averages them over the
#   Wigner samples of a quantum driver, so super-Poissonian modes spread the comb.
# - Delayed vortices of different charge make the harmonic OAM change in time, each charge weighed by its driver's
#   field amplitude (`self_torque`).
# - Next: vector beams, which combine OAM with spin ([9.6](06_vector_beams.ipynb)); vortices in the space-time plane
#   ([9.7](07_spatiotemporal_modes.ipynb)); OAM-entangled harmonic pairs ([9.8](08_oam_pairs_chsh.ipynb)).
