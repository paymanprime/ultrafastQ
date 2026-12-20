# %% [markdown]
# The mode content of a BSV source, which sets its $g^{(2)}$, its pulse-to-pulse jitter and the tail of its intensity
# law, is fixed by the geometry of the source: the pump's waist and bandwidth, the crystal, and what follows it. This
# notebook goes through the source-engineering tools of `ultrafastq.bsv_source`. In space, the pump waist and the
# crystal length set the number of transverse Schmidt modes (Law and Eberly, Phys. Rev. Lett. 92, 127903 (2004)), and
# gain narrowing reduces it. In frequency, an aperture, the filling pressure of a gas-filled fibre (Finger et al.,
# Phys. Rev. Lett. 115, 143602 (2015)) or the dispersion between two crystals (Lemieux et al., Phys. Rev. Lett. 117,
# 183601 (2016)) tune it. At the highest gains the pump runs out of photons, and pump depletion compresses the
# brightest shots.
#
# **You will learn**
# - the transverse Schmidt decomposition in orbital-angular-momentum sectors, the Law-Eberly formula and where the
#   double-Gaussian approximation fails, checked against an independent Cartesian decomposition;
# - gain narrowing of the transverse modes;
# - three spectral knobs: an aperture (mode number against throughput), the fibre pressure and the gap dispersion,
#   and what a one-dimensional spectral model cannot say about the beam-like geometry;
# - stochastic pump depletion shot by shot: an exact photon budget, a shorter tail and a lower $g^{(2)}$.
#
# Library modules used: `ultrafastq.bsv_source` (`depletion_spatial`, `geometries`, `statistics`), `ultrafastq.viz`.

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
# The quantity this notebook engineers, on the card of a high-gain spectral source at gain 2 (the defaults of
# `bsv_source.schmidt_spectrum` otherwise): its Schmidt weights $\lambda_k$, Schmidt number $K$ and effective mode
# number $m_{\rm eff}$, which set the $g^{(2)} = 1 + 1/m_{\rm eff}$ of each arm. The knobs below reshape them in
# space (section 1) and in frequency (section 2).

# %%
viz.draw(viz.sources.pdc(2.0))

# %% [markdown]
# ## 1. Transverse Schmidt modes
#
# The two-photon amplitude of collinear degenerate down-conversion in the transverse wave vectors $q_s, q_i$ is
# $$\psi(q_s, q_i) = \exp\!\left(-|q_s + q_i|^2 w_p^2/4\right)\,\mathrm{sinc}\!\left(L|q_s - q_i|^2/4k_p\right),$$
# with the pump waist $w_p$, the crystal length $L$ and the pump wave number $k_p$. It is invariant under a common
# rotation, so it splits into orbital-angular-momentum (OAM) sectors $\ell$, and `spatial_schmidt` decomposes the
# radial kernel of each sector. Replacing the sinc by the Gaussian $e^{-\alpha x}$ ($\alpha = 0.193$) gives the
# Law-Eberly closed form $K = \tfrac14(w_p/s + s/w_p)^2$ with $s^2 = \alpha L/k_p$ for the whole transverse plane
# (`law_eberly_schmidt_number`), minimal at $w_p = s$. The scan compares the exact sinc kernel, the Gaussian kernel
# and the closed form over the pump waist ($L = 50$, $k_p = 10$ in consistent units, $s = 0.98$).

# %%
from ultrafastq.bsv_source.depletion_spatial import law_eberly_schmidt_number, spatial_schmidt

L_c, k_p = 50.0, 10.0
waists = np.array([0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0])
spatial = []
print(f"{'w_p':>5s} {'K exact (sinc)':>15s} {'K Gaussian kernel':>18s} {'Law-Eberly':>11s} {'weight in l = 0, 1, 2':>24s}")
for w in waists:
    exact = spatial_schmidt(w, L_c, k_p, n_q=120)
    gauss = spatial_schmidt(w, L_c, k_p, n_q=120, kernel="gauss")
    le = law_eberly_schmidt_number(w, L_c, k_p)
    spatial.append((exact["schmidt_number"], gauss["schmidt_number"], le, exact["edge_sector_weight"]))
    sec = exact["sector_weights"]
    print(f"{w:5.1f} {exact['schmidt_number']:15.3f} {gauss['schmidt_number']:18.3f} {le:11.3f} "
          f"{sec[0]:8.3f}{sec[1]:8.3f}{sec[2]:8.3f}")
spatial = np.array(spatial)

# %% [markdown]
# The Gaussian kernel reproduces the closed form, which checks the sector machinery. The exact sinc departs from both
# in either direction: a tight pump sees the slowly decaying sinc tails and has far more modes (17.9 against 3.2 at
# $w_p = 0.3$), the minimum moves from $w_p = s$ to $w_p \approx 2$ (2.3 modes against 1.0 at $w_p = 1$), and a wide
# pump has about half the predicted number (8.1 against 17.1 at $w_p = 8$). The Law-Eberly formula is a guide to the
# scaling, not a substitute for the exact decomposition. As an independent check, the exact amplitude at $w_p = 3$ is
# decomposed directly on a Cartesian $36\times36$ grid of $(q_x, q_y)$, with no use of the OAM structure (the check of
# the validation suite).

# %%
w, L_, kp = 3.0, 50.0, 10.0
q = np.linspace(-6.0, 6.0, 36)
QX, QY = np.meshgrid(q, q, indexing="ij")
qx, qy = QX.ravel(), QY.ravel()
psi = (np.exp(-((qx[:, None] + qx[None, :]) ** 2 + (qy[:, None] + qy[None, :]) ** 2) * w**2 / 4)
       * np.sinc(L_ * ((qx[:, None] - qx[None, :]) ** 2 + (qy[:, None] - qy[None, :]) ** 2) / (4 * kp) / np.pi))
lam = np.linalg.svd(psi, compute_uv=False) ** 2
lam /= lam.sum()
K_cart = 1.0 / np.sum(lam**2)
K_oam = spatial[list(waists).index(3.0), 0]
print(f"w_p = 3: K from OAM sectors {K_oam:.4f}, from the Cartesian SVD {K_cart:.4f} (difference {abs(K_oam / K_cart - 1):.1%})")

fig, ax = plt.subplots()
ax.plot(waists, spatial[:, 0], "o-", label="exact (sinc) amplitude")
ax.plot(waists, spatial[:, 1], "s--", mfc="none", label="Gaussian kernel")
ax.plot(waists, spatial[:, 2], "k:", label="Law-Eberly closed form")
ax.plot([3.0], [K_cart], "x", ms=10, color="C3", label="Cartesian SVD")
ax.set(xscale="log", yscale="log", xlabel=r"pump waist $w_p$ (s = 0.98)", ylabel="transverse Schmidt number K",
       title=r"transverse modes, $L$ = 50, $k_p$ = 10")
ax.set_xticks(waists, [f"{w:g}" for w in waists])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# **Gain narrowing in space.** At high gain the transverse modes narrow like the spectral ones of
# [1.2](02_schmidt_modes_and_gain_narrowing.ipynb). `spatial_modes_vs_gain` runs the gain-dependent solver of
# [1.3](03_gain_dependent_modes_and_time_ordering.ipynb) in every OAM sector, with the depth-resolved amplitude whose
# crystal average is the sinc and one common coupling, normalized so that a rank-one amplitude would give $r = G$.
# A coarser radial grid keeps it quick.

# %%
from ultrafastq.bsv_source.depletion_spatial import spatial_modes_vs_gain

narrow = [spatial_modes_vs_gain(G, 3.0, L_c, k_p, n_q=60, l_max=8, n_phi=48, n_z=20) for G in (0.5, 2.0)]
for res in narrow:
    print(f"G = {res['gain']}: effective mode number {res['mode_number']:.4f} (low-gain Schmidt number "
          f"{res['low_gain_schmidt_number']:.4f}), {res['total_photons']:.3g} photons")

# %% [markdown]
# ## 2. Three spectral knobs
#
# These are one-dimensional spectral models of the published geometries, so their numbers depend on the parameters
# chosen; the trends are the point.
#
# - **Aperture** (`aperture_mode_number`): a hard spectral aperture on both arms of a broadband source cuts the mode
#   number towards one at the cost of throughput (the spatial analogue gave 1.1 modes in Pérez et al., Opt. Lett. 39,
#   2403 (2014)). The source is a Gaussian pump with the phase matching of a crystal of unit length,
#   $\mathrm{sinc}[g_{\rm vm}(\omega_s - \omega_i)/2]$; with $g_{\rm vm} = 0.3$ its spectrum is ten times wider than
#   the pump and it holds 4.5 modes. The aperture is measured in units of the emission half-width, the half width at
#   half maximum of the spectrum ($4.67\sigma_p$ here), so the mode number and the transmitted fraction behind it do
#   not depend on the frequency window. The mode number of the open source does: the sinc tails leave any window,
#   `window_tail` is the fraction of the emission outside it, and the number converges as the inverse of the window
#   (4.21, 4.36 and 4.44 on $\pm32$, $\pm64$ and $\pm128\sigma_p$, towards 4.51).
# - **Gas-filled fibre** (`pcf_bandwidth`): in four-wave mixing in a noble-gas-filled kagome fibre the pressure sets
#   the dispersion, which tightens the frequency correlation and lowers the mode number; a noble gas has no Raman
#   background.
# - **Dispersive gap** (`gvd_scan`): two crystals separated by a dispersive gap interfere with a quadratic spectral
#   phase between them, which reshapes the Schmidt spectrum; a dispersionless gap reproduces one crystal exactly.
#
# The fibre and gap models have sinc tails, so they run on wide windows: $\pm16\sigma_p$ for the fibre and
# $\pm32\sigma_p$ for the gap, whose phase mismatch grows only linearly with the frequency difference. There their
# mode numbers have converged to about 1 % (the fibre against a $\pm32\sigma_p$ window, the gap against
# $\pm48\sigma_p$).

# %%
from ultrafastq.bsv_source import aperture_mode_number, beamlike_jsa, gvd_engineered_spectrum, gvd_scan, pcf_bandwidth

om_ap = np.linspace(-32, 32, 640)
apertures = (2.0, 1.0, 0.75, 0.5, 0.35, 0.25)
ap = [aperture_mode_number(om_ap, 1.0, gvm=0.3, aperture=a) for a in apertures]
ap_narrow = aperture_mode_number(np.linspace(-16, 16, 320), 1.0, gvm=0.3, aperture=0.25)    # half the window
om16 = np.linspace(-16, 16, 240)
pressures = (1.0, 2.0, 5.0, 10.0, 20.0, 40.0)
fibre = [pcf_bandwidth(om16, pressure_bar=p, pump_width=1.0) for p in pressures]
om32 = np.linspace(-32, 32, 480)
F_gap = beamlike_jsa(om32, 1.0, gvm=1.0, matched=True)
dispersions = np.array([0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0])
gap = gvd_scan(F_gap, dispersions)
single = gvd_engineered_spectrum(F_gap, 0.0)
print(f"aperture  : emission half-width {ap[0]['emission_width']:.3f}; open source K = {ap[0]['mode_number_open']:.3f} "
      f"on this window ({ap[0]['window_tail']:.1%} of the emission outside it)")
print("           ", "  ".join(f"a = {a}: K = {x['mode_number']:.3f} ({x['transmitted']:.0%})" for a, x in zip(apertures, ap)))
print(f"            a = 0.25 on half the window: K = {ap_narrow['mode_number']:.4f} ({ap_narrow['transmitted']:.1%}) "
      f"against {ap[-1]['mode_number']:.4f} ({ap[-1]['transmitted']:.1%}); open source K = {ap_narrow['mode_number_open']:.3f}")
print("fibre     :", "  ".join(f"{p:g} bar: K = {x['mode_number']:.3f}" for p, x in zip(pressures, fibre)),
      f"  (Raman-free: {fibre[0]['raman_free']}, {fibre[0]['platform']})")
print("gap       :", "  ".join(f"d = {d:g}: K = {k:.3f}" for d, k in zip(dispersions, gap["mode_number"])),
      f"  tunability x{gap['tunability']:.2f}")
print(f"dispersionless gap: K = {single['mode_number']:.10f} against one crystal {single['mode_number_single_crystal']:.10f}")

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
axes[0].plot([x["transmitted"] for x in ap], [x["mode_number"] for x in ap], "o-")
axes[0].set(xlabel="transmitted fraction", ylabel="mode number K", title="aperture")
axes[1].semilogx(pressures, [x["mode_number"] for x in fibre], "o-")
axes[1].set(xlabel="filling pressure (bar)", ylabel="mode number K", title="gas-filled fibre")
axes[2].plot(dispersions, gap["mode_number"], "o-")
axes[2].set(xlabel="gap dispersion (per unit bandwidth squared)", ylabel="mode number K", title="dispersive gap")
fig.tight_layout()

# %% [markdown]
# **What the spectral model does not contain.** Pérez et al. (Nat. Commun. 6, 7707 (2015)) measured more than two
# orders of magnitude more flux in the beam emitted along the pump's Poynting vector, which stays inside the pump over
# the whole crystal. In the one-dimensional, low-gain spectral model the walk-off only tilts the phase-matching ridge in
# the $(\omega_s, \omega_i)$ plane, and the integral of $\mathrm{sinc}^2$ across the ridge does not depend on the tilt:
# compensating the walk-off leaves the acceptance unchanged. `beamlike_enhancement` returns that ratio, exactly 1, with
# its value on the grid, which reaches it once the window holds the tilted ridge (`window_converged`), and states that
# the flux gain is a high-gain transverse effect outside the model.

# %%
from ultrafastq.bsv_source import beamlike_enhancement

beam = beamlike_enhancement(np.linspace(-48, 48, 720), 1.0, walk_off=6.0, gvm=0.5)
print(f"acceptance, walk-off compensated / uncompensated: {beam['enhancement']} (grid on +-48: "
      f"{beam['enhancement_grid']:.4f}, converged: {beam['window_converged']})")
print(f"flux gain in the scope of the model: {beam['flux_gain_in_scope']} -- {beam['scope']}")

# %% [markdown]
# ## 3. Stochastic pump depletion
#
# Each pair of signal photons costs one pump photon, so at high gain a strong shot can exhaust the pump.
# `depleted_pdc_shots` integrates the degenerate Schmidt modes shot by shot in the truncated-Wigner representation
# (exact for the undepleted, quadratic problem; a large-photon-number approximation otherwise), with the pump amplitude
# shared by all modes and reduced by the photons already made: in every shot
# $N_{\rm pump}(L) + \tfrac12 N_{\rm signal} = N_{\rm pump}(0)$ exactly. Undepleted, the mean photon number is
# $\sum_k\sinh^2 r_k$ and $g^{(2)}$ its closed form; depletion caps the strongest shots, which lowers the mean and
# $g^{(2)}$. All runs share the same random initial quadratures (common random numbers), so the comparison is shot by
# shot. The phenomenological model of the ensemble layer, `statistics.saturate` (a $\tanh$ saturation at a stated
# scale), can be given the same $g^{(2)}$ for comparison.

# %%
from ultrafastq.bsv_source import g2_of, saturate, saturation_scale_for_g2
from ultrafastq.bsv_source.depletion_spatial import depleted_pdc_shots

r_modes = np.array([3.0, 2.0, 1.2, 0.7])
undepleted = depleted_pdc_shots(r_modes, np.inf, n_shots=20000, rng=np.random.default_rng(2))
se = undepleted["photons"].std() / np.sqrt(undepleted["photons"].size)
print(f"undepleted: mean {undepleted['mean_photons']:.2f} +- {se:.2f} (sum sinh^2 r = {undepleted['undepleted_mean']:.2f}), "
      f"g2 {undepleted['g2']:.4f} (closed form {undepleted['undepleted_g2']:.4f})")
depleted = {}
for N_p in (1e4, 1e3, 3e2):
    d = depleted_pdc_shots(r_modes, N_p, n_shots=20000, rng=np.random.default_rng(2))
    budget = np.max(np.abs(d["pump_left"] + 0.5 * d["photons"] - N_p)) / N_p
    depleted[N_p] = (d, budget)
    print(f"pump {N_p:7.0f} photons: mean {d['mean_photons']:7.2f}, g2 {d['g2']:.4f}, mean depletion "
          f"{d['depletion_fraction_mean']:.3f}, brightest shot {d['photons'].max():7.1f}; budget error {budget:.1e}")

d300 = depleted[3e2][0]
base = np.clip(undepleted["photons"], 0.0, None)
i_s = saturation_scale_for_g2(g2_of(np.clip(d300["photons"], 0.0, None)), base)
phenom = saturate(base, i_s) * d300["mean_photons"] / base.mean()
fig, ax = plt.subplots()
bins = np.linspace(0, 600, 61)
ax.hist(undepleted["photons"], bins=bins, histtype="step", density=True, label="undepleted")
ax.hist(d300["photons"], bins=bins, histtype="step", density=True, label="depleted, pump of 300 photons")
ax.hist(phenom, bins=bins, histtype="step", density=True, ls="--", label=r"$\tanh$ saturation, same $g^{(2)}$ (rescaled)")
ax.set(yscale="log", xlabel="signal photons per shot", ylabel="probability density", title="pump depletion caps the tail")
ax.legend(fontsize=8)
fig.tight_layout()
print(f"tanh saturation scale for the same g2: I_s = {i_s:.2f} <I>")

# %% [markdown]
# ## Checks
#
# The Gaussian kernel reproduces the Law-Eberly number and the Cartesian decomposition reproduces the OAM sectors;
# gain narrows the transverse modes; the aperture trades throughput for a mode number near one, the pressure and the
# gap dispersion tune the mode number, and the dispersionless gap is one crystal; the walk-off leaves the spectral
# acceptance unchanged and the beam-like flux gain is flagged as outside the model; the undepleted shots reproduce the
# closed forms, the pump budget is exact in every shot, and depletion lowers the mean and $g^{(2)}$.

# %%
assert np.all(np.abs(spatial[:, 1] / spatial[:, 2] - 1) < 0.01) and np.all(spatial[:, 3] < 1e-3)
assert abs(K_oam / K_cart - 1) < 0.005
assert spatial[0, 0] > 4 * spatial[0, 2] and spatial[list(waists).index(1.0), 0] > 2 * spatial[list(waists).index(1.0), 2]
assert spatial[-1, 0] < 0.6 * spatial[-1, 2] and np.argmin(spatial[:, 0]) == list(waists).index(2.0)
assert narrow[1]["mode_number"] < narrow[0]["mode_number"] < narrow[0]["low_gain_schmidt_number"]
Ks_ap = [x["mode_number"] for x in ap]
assert np.all(np.diff(Ks_ap) < 0) and Ks_ap[-1] < 1.1 and 0.1 < ap[-1]["transmitted"] < 0.2 and Ks_ap[0] > 3
assert abs(ap_narrow["mode_number"] / ap[-1]["mode_number"] - 1) < 1e-3 and abs(ap_narrow["transmitted"] / ap[-1]["transmitted"] - 1) < 3e-3
assert ap_narrow["mode_number_open"] < ap[0]["mode_number_open"] < 4.51 and ap[0]["window_tail"] < ap_narrow["window_tail"]
Ks_f = [x["mode_number"] for x in fibre]
assert np.all(np.diff(Ks_f) < 0) and Ks_f[0] < 5 and all(x["raman_free"] for x in fibre)
assert abs(single["mode_number"] - single["mode_number_single_crystal"]) < 1e-9 and gap["tunability"] > 2
assert np.all(np.diff(gap["mode_number"][1:]) > 0) and gap["mode_number"][1] < gap["mode_number"][0]
assert beam["enhancement"] == 1.0 and abs(beam["enhancement_grid"] - 1) < 0.01 and beam["window_converged"]
assert not beam["flux_gain_in_scope"]
assert abs(undepleted["mean_photons"] - undepleted["undepleted_mean"]) < 4 * se
assert abs(undepleted["g2"] / undepleted["undepleted_g2"] - 1) < 0.03
means = [undepleted["mean_photons"]] + [depleted[N][0]["mean_photons"] for N in (1e4, 1e3, 3e2)]
g2s = [undepleted["g2"]] + [depleted[N][0]["g2"] for N in (1e4, 1e3, 3e2)]
assert np.all(np.diff(means) < 0) and np.all(np.diff(g2s) < 0)
assert all(b < 1e-12 for _, b in depleted.values())
assert abs(g2_of(phenom) - g2_of(np.clip(d300["photons"], 0.0, None))) < 1e-4
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The transverse mode number follows from the pump waist and the crystal; the exact sinc amplitude can differ from
#   the Law-Eberly formula by a factor of two either way, so decompose it exactly.
# - High gain narrows the transverse modes as it narrows the spectral ones.
# - Apertures, fibre pressure and a dispersive gap are three knobs on the spectral mode number; an aperture pays in
#   throughput. The flux gain of the beam-like geometry is a high-gain transverse effect, outside the spectral model,
#   and `beamlike_enhancement` says so.
# - Pump depletion, computed shot by shot with an exact photon budget, caps the brightest shots and lowers $g^{(2)}$.
# - Choosing the knobs for a target: [1.13](13_inverse_design.ipynb). How the tail feeds a strong-field average:
#   [1.7](07_intensity_ensemble.ipynb).
