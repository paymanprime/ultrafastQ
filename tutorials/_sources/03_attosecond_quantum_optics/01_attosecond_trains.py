# %% [markdown]
# High harmonics leave the atom as a train of attosecond bursts, one per half-cycle of the driver. Each burst is
# made of electrons that tunnel out near a field crest and return to the ion. The time at which each harmonic is
# emitted depends on the driver's intensity, so a driver whose intensity fluctuates from shot to shot, such as bright
# squeezed vacuum (BSV), gives bursts that arrive at different times on every shot. This notebook builds the train of a
# single shot, first in the classical three-step picture and then from the depleted quantum orbits. It then shows how
# the shots of a BSV driver scatter in timing. The statistics of that scatter, certified, are the subject of the
# showcase [3.13](13_showcase_attosecond_metrology.ipynb).
#
# In a field $E_0\cos\omega t$ an electron born at phase $\varphi_b$ returns at phase $\varphi_r$ with kinetic energy
# $2U_p\,g(\varphi_r)$, where $U_p = E_0^2/4\omega^2$ and $g$ peaks at $1.587$ (the $3.17\,U_p$ cutoff). On the
# short branch $g$ rises with $\varphi_r$, so harmonic $\Omega$ is emitted at
#
# $$t_e(\Omega) = \frac{1}{\omega}\, g_{\rm short}^{-1}\!\left(\frac{\Omega - I_p}{2U_p}\right),\qquad
# \frac{dt_e}{d\Omega} = \frac{1}{2U_p\,\omega\, g'(\varphi_r)} \propto \frac{1}{I}.$$
#
# The derivative is the attochirp: higher harmonics come later, by an amount that halves when the intensity doubles.
#
# **You will learn**
# - the short branch of the classical returns and the cutoff it ends at;
# - the emission times and the attochirp of argon, compared with a measurement;
# - the burst of one shot over one half-cycle and over a whole depleted pulse (quantum orbits);
# - why shots of a fluctuating driver emit at different times, and what depletion does to the strongest shots.
#
# Library modules used: `ultrafastq.atto_interferometry.attosecond_trains`,
# `ultrafastq.atto_interferometry.depleted_trains`, `ultrafastq.ensembles.estimators`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

AU_AS = 24.188843          # attoseconds per atomic unit of time
HARTREE_EV = 27.211386
AU_I = 3.50944758e16       # W/cm^2 of a field amplitude of 1 a.u.
W = 0.057                  # 800 nm in atomic units
IP_AR = 15.7596 / HARTREE_EV

# %% [markdown]
# The experiment as a setup: single-mode BSV at a mean $1.5\times10^{14}$ W/cm² and 800 nm on an argon jet, and the
# band H13-H25 that the trains of sections 3-5 are made of, which the train functions select (`orders`).

# %%
from ultrafastq.drivers import BSVDriver
from ultrafastq.media import GasJet

band_filter = viz.modelled("band H13-H25", by="ultrafastq.atto_interferometry.attosecond_trains.shot_train",
                           glyph="filter", takes=("harmonic",), gives=("same",), orders="13-25")
viz.setup(BSVDriver(n_modes=1), GasJet(Ip=IP_AR), band_filter,
          run=dict(mean_intensity_wcm2=1.5e14, omega=W))

# %% [markdown]
# ## 1. The short branch of the classical returns
#
# `short_branch()` solves the return condition of the classical electron for births between the crest and the
# zero of the field. It returns $g = E_{\rm kin}/2U_p$ against the return phase on the short branch. The largest
# return energy, $2 \times 1.587\,U_p = 3.17\,U_p$, is reached by the electron that returns $252°$ after the crest.
# Later returns belong to the long branch, which phase matching suppresses in a gas jet.

# %%
from ultrafastq.atto_interferometry.attosecond_trains import attochirp, emission_time, short_branch

g, phi_r = short_branch()
k_cut = int(np.argmax(g))
print(f"largest return energy: {2 * g[k_cut]:.4f} Up at a return phase of {np.degrees(phi_r[k_cut]):.1f} deg")
print(f"short branch: return phases {np.degrees(phi_r.min()):.0f}-{np.degrees(phi_r[k_cut]):.0f} deg after the crest")

fig, ax = plt.subplots()
ax.plot(np.degrees(phi_r), 2 * g)
ax.axhline(3.17, ls=":", color="k", label="3.17 $U_p$")
ax.set(xlabel="return phase after the field crest (deg)", ylabel="return energy ($U_p$)",
       title="Classical returns, short branch")
ax.legend()
fig.tight_layout()

# %% [markdown]
# The whole three-step picture behind that branch, drawn by the `three_step` view for argon at $1.5\times10^{14}$
# W/cm² and 800 nm: the field-bent potential, the return energy against the birth phase (its maximum the same
# $3.17\,U_p$), and the trajectories. Its badge reads "caution": the Keldysh parameter, 0.94, lies within 10 % of 1.

# %%
viz.mechanism(name="three_step", intensity_wcm2=1.5e14, omega=W, Ip=IP_AR)

# %% [markdown]
# ## 2. Emission times and the attochirp of argon
#
# `emission_time` maps a photon energy to its emission time on the short branch (`nan` above the cutoff).
# Lopez-Martens et al., PRL 94, 033001 (2005), measured the group-delay dispersion of argon's plateau (H17-H27)
# driven at 800 nm and about $1.4\times10^{14}$ W/cm²: $2.1\times10^{-32}$ s², i.e. 31.9 as/eV. The
# classical short branch gives the slope below. It contains no quantum-orbit correction, and the experiment's
# intensity is an estimate, so agreement within tens of percent is what to expect (the validation record
# `attosecond_trains` allows 40 %).

# %%
orders = np.arange(13, 33, 2)
fig, ax = plt.subplots()
for I in (1.0e14, 1.4e14, 2.0e14, 3.0e14):
    te = emission_time(orders * W, I, IP_AR, W) * AU_AS
    ax.plot(orders, te, "o-", ms=4, label=f"{I:.1e} W/cm$^2$")
ax.set(xlabel="harmonic order", ylabel="emission time after the crest (as)",
       title="Short-trajectory emission times, argon, 800 nm")
ax.legend(fontsize=8)
fig.tight_layout()

plateau = np.arange(17, 28, 2) * W
te_lm = emission_time(plateau, 1.4e14, IP_AR, W) * AU_AS
slope = float(np.polyfit(plateau * HARTREE_EV, te_lm, 1)[0])
measured = 2.1e-32 / 6.582119569e-16 * 1e18            # s^2 -> as per eV (hbar = 6.582e-16 eV s)
print(f"group delay over H17-H27 at 1.4e14 W/cm^2: {slope:.1f} as/eV (measured {measured:.1f} as/eV, "
      f"{100 * (slope / measured - 1):+.0f} %)")

# %% [markdown]
# The attochirp scales as $1/I$ at a fixed position in the plateau, $(\Omega - I_p)/U_p$. Doubling the intensity at
# the same relative position halves it exactly; at a fixed harmonic it also falls, because that harmonic moves down
# the plateau.

# %%
up = lambda I: I / AU_I / (4 * W**2)                    # noqa: E731  (Up in a.u.)
x_rel = 1.2                                            # (Omega - Ip) / Up
ratio = float(attochirp(np.array([IP_AR + x_rel * up(1.5e14)]), 1.5e14, IP_AR, W)[0]
              / attochirp(np.array([IP_AR + x_rel * up(3.0e14)]), 3.0e14, IP_AR, W)[0])
print(f"attochirp at (Omega - Ip)/Up = {x_rel}: 1.5e14 against 3e14 W/cm^2 gives a ratio of {ratio:.5f}")
for I in (1.0e14, 1.5e14, 3.0e14):
    a19 = attochirp(np.array([19 * W]), I, IP_AR, W)[0] * AU_AS * W
    print(f"  H19 at {I:.1e} W/cm^2: {a19:5.1f} as per harmonic order")

# %% [markdown]
# ## 3. The burst of one shot over a half-cycle
#
# `shot_train` gives each harmonic the phase $\phi_q = \int t_e\,d\Omega$ of its emission time and sums the comb over
# one period of the train. Odd harmonics are spaced by $2\omega$, so the period is $\pi/\omega$ (half a cycle), and
# the window (the result's `"window"`) is centred on the harmonics' mean emission time, weighted by their
# intensities. The amplitudes are a
# flat plateau, as phase matching leaves them. The chirp stretches the burst beyond its Fourier limit, which the same
# sum gives with all phases set to zero.

# %%
from ultrafastq.atto_interferometry.attosecond_trains import shot_train

band = list(range(13, 27, 2))                          # H13-H25
one = shot_train(None, band, 1.5e14, IP_AR, W)
t0, t1 = one["window"]
t = np.linspace(t0, t1, 2048, endpoint=False)
oq = np.array(band) * W
te_band = emission_time(oq, 1.5e14, IP_AR, W)
phi = np.concatenate([[0.0], np.cumsum(0.5 * (te_band[1:] + te_band[:-1]) * np.diff(oq))])
chirped = np.abs(np.exp(-1j * (np.outer(t, oq) - phi)).sum(axis=1)) ** 2
flat = np.abs(np.exp(-1j * np.outer(t - one["timing"], oq)).sum(axis=1)) ** 2   # same harmonics, no chirp


def fwhm(x, y):
    """Width of the contiguous region around the maximum above half of it."""
    k = int(np.argmax(y))
    lo, hi = k, k
    while lo > 0 and y[lo - 1] >= 0.5 * y[k]:
        lo -= 1
    while hi < len(y) - 1 and y[hi + 1] >= 0.5 * y[k]:
        hi += 1
    return x[hi] - x[lo]


print(f"argon H13-H25 at 1.5e14 W/cm^2: burst at {one['timing'] * AU_AS:.0f} as after the crest, "
      f"FWHM {one['fwhm'] * AU_AS:.0f} as ({one['n_harmonics']} harmonics)")
print(f"Fourier limit of the same harmonics: FWHM {fwhm(t, flat) * AU_AS:.0f} as")

fig, ax = plt.subplots()
ax.plot(t * AU_AS, chirped / chirped.max(), label="short-branch phases (chirped)")
ax.plot(t * AU_AS, flat / flat.max(), "--", label="flat phases (Fourier limit)")
ax.set(xlabel="time after the field crest (as)", ylabel="$|E_{\\rm XUV}(t)|^2$ (normalized)",
       title="One burst of argon H13-H25 at 1.5e14 W/cm$^2$")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The same burst drawn by the `attosecond_train` view from `train_profile`, the train of the same flat plateau of
# H13-H25, with its FWHM and timing marked; its check compares H25 with the cutoff $(I_p + 3.17U_p)/\omega$ at this
# intensity, H28.5, and passes at their ratio, 0.88.

# %%
viz.mechanism(name="attosecond_train", intensity_wcm2=1.5e14, Ip=IP_AR, omega=W, q_min=13, q_max=25)

# %% [markdown]
# The train built order by order, as the `attosecond_train` animation draws it: four of its seven frames, from H13
# alone, a constant intensity, to H13-H25. Each pair of orders added narrows the bursts, from 414 as with H13-H17 to
# 185 as with all seven. In a notebook `viz.animate(...)` plays the seven frames itself, and `.save` writes them as
# HTML.

# %%
viz.animate(name="attosecond_train", intensity_wcm2=1.5e14, Ip=IP_AR, omega=W, q_min=13).strip(4)

# %% [markdown]
# ## 4. The whole pulse from the depleted quantum orbits
#
# `depleted_shot_train` replaces the classical times and the flat plateau by the short-branch amplitude of the
# quantum orbits over a whole 8-cycle $\sin^2$ pulse, with the ground state depleted by ADK ionization. The XUV field
# filtered to H13-H25 is cut into half-cycle windows. For each burst the function reports its energy, centroid and
# FWHM; for the train, its centroid in the envelope and the number of bursts above 10 % of the strongest.
#
# The quantum-orbit search tries starting points that diverge; the library flags them and drops them. The
# floating-point warnings of those trials are therefore harmless, and `np.errstate` silences them around these calls
# only.

# %%
from ultrafastq.atto_interferometry.depleted_trains import depleted_shot_train


def depleted(I, **kw):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):   # diverging saddle trials, dropped by the library
        return depleted_shot_train(np.sqrt(I / AU_I), W, IP_AR, orders=(13, 25), **kw)


T = 2 * np.pi / W
shots = {}
for I in (1.0e14, 8.0e14):
    shots[I] = {dep: depleted(I, depletion=dep) for dep in (True, False)}
    a, b = shots[I][True], shots[I][False]
    print(f"{I:.1e} W/cm^2: ionized {a['ionization_fraction']:.2e}; XUV energy with/without depletion {a['energy'] / b['energy']:.3f}; "
          f"train centroid {a['centroid'] / T:.2f} / {b['centroid'] / T:.2f} cycles; bursts {a['n_bursts']} / {b['n_bursts']}; "
          f"dominant burst FWHM {a['dominant_fwhm'] * AU_AS:.0f} as")

# %% [markdown]
# The ground state of the strong shot, drawn by the `depletion` view at $8\times10^{14}$ W/cm² in the same
# eight-cycle pulse: it is empty before the peak. Its badge reads "outside validity": the peak field exceeds argon's
# barrier-suppression field, where the ADK rate leaves its regime; the trend, saturation on the rising edge, is what
# the trains below rest on.

# %%
viz.mechanism(name="depletion", intensity_wcm2=8.0e14, omega=W, Ip=IP_AR, n_cycles=8)

# %% [markdown]
# Below saturation (left) depletion changes nothing: the train sits in the middle of the pulse. At
# $8\times10^{14}$ W/cm² the ground state is empty before the peak, so the later half-cycles emit almost nothing and
# the train moves to the leading edge (right), where the field is weaker than the shot's peak. Each curve is
# normalized to its own maximum; the legend gives the depleted train's energy relative to the undepleted one.

# %%
fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
for ax, I in zip(axes, shots):
    b = shots[I][False]
    for dep in (False, True):
        s = shots[I][dep]
        ax.plot(s["t"] / T, s["intensity_profile"] / s["intensity_profile"].max(), lw=0.8,
                label=f"with depletion (energy x{s['energy'] / b['energy']:.3f})" if dep else "without depletion")
    ax.set(xlabel="time (optical cycles)", title=f"{I:.0e} W/cm$^2$")
    ax.legend(fontsize=8, loc="upper left")
axes[0].set_ylabel("$|E_{\\rm XUV}(t)|^2$, each normalized")
fig.tight_layout()

# %% [markdown]
# ## 5. Shots of a bright-squeezed-vacuum driver
#
# The pulse energy of single-mode BSV fluctuates from shot to shot: its intensity follows the Gamma law of shape
# $M/2 = 1/2$, the $\chi^2_1$ law of one squeezed mode (`GammaIntensityLaw(mean, n_modes=1)`; an exponential law
# would be thermal light), so most shots are weak and a few are several times the mean. The cell below takes shots
# at nine quantiles of that law around the mean $1.5\times10^{14}$ W/cm² and gives each its burst timing from both
# models. The quantum-orbit delays are measured from the classical emission time of the band's centre (H19) at the
# mean intensity, so that all shots share one reference.

# %%
from ultrafastq.ensembles.estimators import GammaIntensityLaw

law = GammaIntensityLaw(1.5e14, 1.0)
quantiles = np.array([0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.97, 0.995])
I_shots = law.ppf(quantiles)
phi_ref = float(emission_time(np.array([19 * W]), 1.5e14, IP_AR, W)[0] * W)

rows = []
for q, I in zip(quantiles, I_shots):
    flat_shot = shot_train(None, band, I, IP_AR, W)
    qo = depleted(I, phi_ref=phi_ref)
    rows.append((q, I, flat_shot["timing"], flat_shot["n_harmonics"], qo["train_delay"] + phi_ref / W,
                 qo["ionization_fraction"], qo["centroid"]))
print(f"{'quantile':>8s} {'I (W/cm^2)':>11s} {'harmonics':>9s} {'flat plateau (as)':>17s} {'quantum orbits (as)':>19s} "
      f"{'ionized':>8s} {'train centroid (cycles)':>23s}")
for q, I, tf, nh, tq, ion, cen in rows:
    print(f"{q:8.3f} {I:11.2e} {nh:9d} {tf * AU_AS:17.0f} {tq * AU_AS:19.0f} {ion:8.3f} {cen / T:23.2f}")

# %% [markdown]
# The timing over many shots, drawn by the `timing_jitter` view: 384 quadrature nodes of the intensity law of
# single-mode BSV around the same mean, each burst's timing from the flat-plateau train of H13-H25, against the shot's
# intensity. The band is the mean timing and its spread, each shot weighted by the energy of its train, as a detector
# integrates the bursts: for the flat plateau that energy is the number of harmonics below the shot's cutoff. The
# view's badge reads "outside validity" (✕): the view states its model, the classical return times of each shot on a
# flat plateau, and checks the share of that weight that comes from shots above argon's barrier-suppression intensity,
# $2.5\times10^{14}$ W/cm² (the dashed line): 40 %, so two fifths of the mean timing rest on shots the model does not
# describe, and the view also gives the mean over the shots below it. Above it the ground state is depleted during
# the pulse (with ADK in this pulse, 7 % by the peak at $2.5\times10^{14}$ W/cm² and 42 % at $4\times10^{14}$; it
# empties before the peak only from about $6\times10^{14}$, as at the $8\times10^{14}$ of §4); the model leaves that
# depletion out.

# %%
viz.mechanism(name="timing_jitter", mean_wcm2=1.5e14, Ip=IP_AR, omega=W, n_modes=1.0, q_min=13, q_max=25)

# %% [markdown]
# Both models agree on the mechanism: a stronger shot reaches a given harmonic at a lower $(\Omega - I_p)/U_p$, so it
# emits the band earlier, and its attochirp is smaller. Across the bulk of the BSV law the burst moves by a few
# hundred attoseconds, comparable to the burst itself. The strongest shots saturate the atom; their trains move to the
# leading edge of the pulse, where depletion holds the emitting field near the saturation intensity. Whether that
# clamps the timing statistics is the question of the showcase [3.13](13_showcase_attosecond_metrology.ipynb).

# %%
I_arr = np.array([r[1] for r in rows])
fig, ax = plt.subplots()
ax.plot(I_arr, [r[2] * AU_AS for r in rows], "o-", label="flat plateau, one half-cycle")
ax.plot(I_arr, [r[4] * AU_AS for r in rows], "s-", label="quantum orbits, depleted pulse")
ax.axvline(1.5e14, ls=":", color="k", label="mean intensity")
ax.set(xscale="log", xlabel="shot peak intensity (W/cm$^2$)", ylabel="burst time after the crest (as)",
       title="Burst timing of single BSV shots, argon H13-H25")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The classical cutoff ($3.17\,U_p$ at $252°$), the exact $1/I$ scaling of the attochirp, the attochirp against the
# measurement of Lopez-Martens et al. (within the record's 40 %), a chirped burst longer than its Fourier limit,
# depletion that leaves a weak shot unchanged (the record's 0.2 %) and moves a saturated shot's train at least half a
# cycle earlier, and burst times that fall as the shot intensity rises in both models.

# %%
assert abs(g[k_cut] - 1.5866) < 2e-3 and abs(np.degrees(phi_r[k_cut]) - 252.0) < 1.0
assert abs(ratio - 2.0) < 1e-3
assert abs(slope / measured - 1) < 0.4
assert one["n_harmonics"] == 7 and one["fwhm"] > fwhm(t, flat)
assert one["window"][0] < one["timing"] < one["window"][1] and abs((t1 - t0) / (np.pi / W) - 1) < 1e-3
weak = shots[1.0e14]
assert abs(weak[True]["energy"] / weak[False]["energy"] - 1) < 2e-3 and weak[True]["ionization_fraction"] < 1e-3
strong = shots[8.0e14]
assert strong[True]["ionization_fraction"] > 0.9
assert (strong[False]["centroid"] - strong[True]["centroid"]) / T > 0.5
tf = np.array([r[2] for r in rows if r[3] >= 2])
tq = np.array([r[4] for r in rows])
assert np.all(np.diff(tf) < 0)
assert tq[-1] < tq[0]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Short trajectories emit harmonic $\Omega$ at $t_e(\Omega)$; the attochirp $dt_e/d\Omega \propto 1/I$ stretches
#   the burst (185 as for argon H13-H25 at $1.5\times10^{14}$ W/cm², against a 170 as Fourier limit).
# - The depleted quantum orbits give the whole train of a shot; a saturating shot emits from the leading edge of
#   its pulse.
# - Under a BSV driver every shot has its own intensity and hence its own burst time: the attosecond train jitters.
#   The certified jitter is in [3.13](13_showcase_attosecond_metrology.ipynb).
# - Next: interferometry with quantized fields, starting with RABBITT ([3.2](02_quantized_rabbitt.ipynb)).
# - Related: the quantum state of the harmonics themselves, [chapter 2](../02_quantum_hhg/README.md); the BSV driver,
#   [chapter 1](../01_bright_squeezed_vacuum/README.md).
