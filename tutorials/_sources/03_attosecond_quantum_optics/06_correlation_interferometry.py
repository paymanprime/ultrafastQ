# %% [markdown]
# Two-mode bright squeezed vacuum (TMBSV) is made by down-converting the driver: a signal and an idler photon with
# $\omega_s + \omega_i = \omega$, produced in pairs. Their amplitudes fluctuate wildly from shot to shot, but the
# phase of the product $\alpha_s\alpha_i$ is locked to the pump. Shonfeld et al. (*Attosecond correlation
# interferometry*, a preprint) let a weak TMBSV perturb high-harmonic generation. The strong driver makes the odd
# harmonics, and the perturbation adds:
#
# - **first-order lines** at $2N \pm \omega_s/\omega$ (the signal family) and $2N \pm \omega_i/\omega$ (the idler
#   family), which copy the shot-to-shot fluctuations of one arm;
# - **even harmonics** $2N$, reached by two indistinguishable second-order pathways: from $2N-1$ absorbing a signal
#   and an idler photon, or from $2N+1$ emitting them. With TMBSV the two pathways interfere on every shot, and the even
#   harmonics oscillate with the delay of the BSV.
#
# The library computes the line amplitudes from the Lewenstein dipole expanded in the weak fields
# (`semiclassical.perturbed_hhg`), so their coefficients and phases come from the SFA, not from fits. The BSV is
# sampled from its Wigner function in the high-gain limit. The independent thermal arms with the same intensities
# are the classical control throughout.
#
# **You will learn**
# - the $g^{(2)}$ laws of the line families, and why the even-line $g^{(2)}$ alone cannot reveal the correlation;
# - how the even harmonics become a phase-sensitive probe of the signal-idler lock;
# - the signal-idler correlations in shot-resolved spectra, their Schmidt number, and the joint suppression of the
#   fluctuations in time.
#
# Library modules used: `ultrafastq.atto_interferometry.correlation_interferometry`, `ultrafastq.expdesign`, `ultrafastq.viz`.

# %%
from dataclasses import replace

import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# The default case as its card draws it: krypton ($I_p$ = 14 eV) at 800 nm and $10^{14}$ W/cm², perturbed by
# twin-beam BSV of $10^9$ W/cm² per arm with a 0.9 eV signal and the idler at energy conservation (0.65 eV), the
# harmonics 12.5-24.5 analysed shot by shot.

# %%
from ultrafastq.atto_interferometry.correlation_interferometry import CorrelationSetup

viz.draw(CorrelationSetup())

# %% [markdown]
# ## 1. Shot-by-shot TMBSV
#
# `tmbsv_amplitudes` draws Wigner samples of the two-mode squeezed vacuum with $\sinh^2 r$ photons per mode, rotated
# so that $\langle\alpha_s\alpha_i\rangle = e^{i\varphi_p}\sinh r\cosh r$ with the pump phase $\varphi_p$.
# `correlated=False` gives the control: independent thermal arms with the same $\langle|\alpha|^2\rangle$.

# %%
from ultrafastq.atto_interferometry.correlation_interferometry import tmbsv_amplitudes

r = np.arcsinh(2.0)                                       # 4 photons per mode
a_s, a_i = tmbsv_amplitudes(200000, 4.0, pump_phase=0.7, rng=np.random.default_rng(3))
b_s, b_i = tmbsv_amplitudes(200000, 4.0, correlated=False, rng=np.random.default_rng(3))
m_si = np.mean(a_s * a_i)
print(f"TMBSV:   <|a_s|^2> = {np.mean(np.abs(a_s) ** 2):.3f} (sinh^2 r + 1/2 = {np.sinh(r) ** 2 + 0.5:.3f}), "
      f"|<a_s a_i>| = {abs(m_si):.3f} (sinh r cosh r = {np.sinh(r) * np.cosh(r):.3f}), phase {np.angle(m_si):.3f} rad")
print(f"control: <|a_s|^2> = {np.mean(np.abs(b_s) ** 2):.3f}, |<a_s a_i>| = {abs(np.mean(b_s * b_i)):.3f}")

# %% [markdown]
# The pair as `comb_graph` draws it: the two-mode squeezed vacuum of four photons per mode ($r = $ arcsinh 2), its
# two modes joined by their log-negativity, $2r/\ln 2 = 4.17$ bits. Each arm alone is thermal; the edge is what the
# locked $\langle\alpha_s\alpha_i\rangle$ of the samples carries. The badge reads "? validity unknown": the view
# checks nothing for a Gaussian state.

# %%
from ultrafastq.gaussian_multimode import MultimodeGaussianState

pair = MultimodeGaussianState.two_mode_squeezed(r)
viz.mechanism(MultimodeGaussianState(pair.mean, pair.cov, modes=("signal", "idler")), "comb_graph")

# %% [markdown]
# ## 2. The lines and their photon statistics
#
# `CorrelationSetup` holds the default case: krypton at 800 nm and $10^{14}$ W/cm², a 0.9 eV signal and the idler at
# energy conservation (0.65 eV), harmonics 12.5-24.5. `correlation_response` computes the perturbed lines. In the
# perturbative limit (weak BSV, second order) the intensities summed over $M$ independent coherence cells obey closed
# laws (`g2_laws`). The first-order lines follow $1 + 1/M$, thermal statistics. The even lines follow $(M+5)/M$
# for TMBSV, whatever the two pathways' weights. For independent arms they follow
# $1 + [3 + 8\rho^2/(1+\rho^2)^2]/M$, with $\rho = |c_+/c_-|$ the ratio of the pathways. The two coincide when the
# pathways are equal, so the even-line $g^{(2)}$ alone cannot tell correlated arms from independent ones.

# %%
from ultrafastq.atto_interferometry.correlation_interferometry import (
    CorrelationSetup, correlation_response, g2_laws, line_statistics, pathway_ratios, simulate_shots)

weak = correlation_response(replace(CorrelationSetup(), bsv_intensity=1e8, max_order=2))
print(f"{len(weak['lines'])} lines; driver {weak['setup'].intensity:.0e} W/cm^2 at {weak['setup'].wavelength_nm:.0f} nm; "
      f"signal {weak['setup'].signal_ev} eV, idler {weak['setup'].idler:.3f} eV")

g2_rows = {}
for M in (1, 2):
    for corr in (True, False):
        sh = simulate_shots(weak, 100000, n_cells=M, correlated=corr, rng=np.random.default_rng(11))
        st = line_statistics(sh["intensities"][:, 0, :])
        groups = sh["bins"]["groups"]
        first = [k for k, x in enumerate(groups) if x in ("s+", "s-", "i+", "i-")]
        even = [k for k, x in enumerate(groups) if x == "even"]
        orders = [int(round(sh["bins"]["centers"][k])) for k in even]
        rho = pathway_ratios(weak, orders)
        law_even = np.array([g2_laws(M, correlated=corr, pathway_ratio=p)["pair_cells"] for p in rho])
        g2_rows[(M, corr)] = (st["g2"][first], st["g2"][even], law_even, g2_laws(M)["first_order"])
        print(f"M = {M}, {'TMBSV      ' if corr else 'independent'}: first-order g2 {st['g2'][first].mean():.3f} "
              f"(law {g2_laws(M)['first_order']:.3f}); even g2 {np.round(st['g2'][even], 2)} (laws {np.round(law_even, 2)})")
print("pathway ratios rho of the even harmonics:", ", ".join(f"H{n} {x:.2f}" for n, x in zip(orders, rho)))

# %% [markdown]
# ## 3. The even harmonics as the phase-sensitive probe
#
# Delaying the BSV by $\tau$ multiplies each weak-field amplitude by $e^{i\omega_j\tau}$. The two pathways to an even
# harmonic then differ by $2(\omega_s + \omega_i)\tau$, and the shot-averaged even lines oscillate at
# $2(\omega_s+\omega_i)$ if, and only if, the phase of $\alpha_s\alpha_i$ is locked. `delay_oscillation` fits that
# oscillation for 16 delays over one driver cycle.

# %%
from ultrafastq.atto_interferometry.correlation_interferometry import delay_oscillation

w_sum = weak["weak_omegas"][0] + weak["weak_omegas"][1]
delays = np.linspace(0, 2 * np.pi / weak["omega"], 16, endpoint=False)
osc = {}
fig, ax = plt.subplots()
for corr in (True, False):
    sh = simulate_shots(weak, 4000, delays=delays, correlated=corr, rng=np.random.default_rng(5))
    mean_I = sh["intensities"].mean(axis=0)                                  # (delays, bins)
    groups = sh["bins"]["groups"]
    even = [k for k, x in enumerate(groups) if x == "even"]
    first = [k for k, x in enumerate(groups) if x in ("s+", "s-", "i+", "i-")]
    fit = delay_oscillation(delays, mean_I, 2 * w_sum)
    osc[corr] = (fit["visibility"][even], fit["visibility"][first])
    k = even[1]
    label = "TMBSV" if corr else "independent arms"
    ax.plot(delays / (2 * np.pi / weak["omega"]), mean_I[:, k] / mean_I[:, k].mean(), "o-", ms=3,
            label=f"{sh['bins']['labels'][k]}, {label}: V = {fit['visibility'][k]:.2f}")
    print(f"{label:16s}: even-harmonic visibilities {np.round(fit['visibility'][even], 3)}; "
          f"first-order lines at most {fit['visibility'][first].max():.1e}")
ax.set(xlabel="BSV delay (driver cycles)", ylabel="mean line intensity (normalized)",
       title="Even harmonic against the delay of the BSV")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. Signal-idler correlations in shot-resolved spectra
#
# At the full default strength (BSV of $10^9$ W/cm² per arm, fourth order), shot-resolved spectra show the pair
# correlation directly. The Pearson correlation between the signal and idler families is near 1 for TMBSV and near 0
# for independent arms. The odd harmonics anticorrelate with both: in the expansion a stronger BSV shot lowers the
# odd lines (by a few percent for the strongest shots). `expdesign.schmidt_mode_decomposition` of the covariance of the 24
# first-order lines counts their supermodes: one for TMBSV, where every line follows the common pair amplitude, and
# two for independent arms.

# %%
from ultrafastq.expdesign import schmidt_mode_decomposition

full = correlation_response(CorrelationSetup())
pearson, schmidt, decs = {}, {}, {}
for corr in (True, False):
    sh = simulate_shots(full, 6000, correlated=corr, rng=np.random.default_rng(6))
    I = sh["intensities"][:, 0, :]
    P = line_statistics(I)["pearson"]
    groups = sh["bins"]["groups"]
    s_ = [k for k, x in enumerate(groups) if x.startswith("s")]
    i_ = [k for k, x in enumerate(groups) if x.startswith("i")]
    o_ = [k for k, x in enumerate(groups) if x == "odd"]
    pearson[corr] = (P[np.ix_(s_, i_)].mean(), P[np.ix_(s_, o_)].mean())
    decs[corr] = schmidt_mode_decomposition(np.cov(I[:, s_ + i_].T))
    schmidt[corr] = decs[corr]["schmidt_number"]
    print(f"{'TMBSV' if corr else 'independent arms':16s}: signal-idler Pearson {pearson[corr][0]:+.3f}, signal-odd "
          f"{pearson[corr][1]:+.3f}; Schmidt number of the {len(s_ + i_)} first-order lines {schmidt[corr]:.3f}")

# %% [markdown]
# The two decompositions as `viz.draw` draws them, each by its Schmidt weights with $K$: the 24 first-order lines of
# TMBSV in one supermode, those of independent arms in two. The badges read "? no validity statement":
# `schmidt_mode_decomposition` states none.

# %%
display(viz.draw(decs[True]), viz.draw(decs[False]))

# %% [markdown]
# ## 5. Joint suppression of the fluctuations in time
#
# The fluctuations of the XUV field in time, $F(t) = \langle|E(t)|^2\rangle$ over shots, follow from the line
# amplitudes (`fluctuation_profile`). Each family alone fluctuates wherever it emits. For TMBSV, the signal-emission
# and idler-absorption lines carry the same random factor, so the joint field interferes. Its fluctuations double in
# one half-cycle and almost vanish in the next: $R = F_{\rm joint}/(F_s + F_i)$ swings between about 2 and 0.
# Independent arms give $R = 1$. Changing the pump phase by $\pi$ moves the silent half-cycle by half a cycle.

# %%
from ultrafastq.atto_interferometry.correlation_interferometry import joint_suppression

T = 2 * np.pi / full["omega"]
t = np.linspace(-T / 2, T / 2, 801)
js = joint_suppression(full, simulate_shots(full, 3000, keep_amplitudes=True, rng=np.random.default_rng(7)), t)
ind = joint_suppression(full, simulate_shots(full, 3000, correlated=False, keep_amplitudes=True, rng=np.random.default_rng(7)), t)
jp = joint_suppression(full, simulate_shots(full, 3000, pump_phase=np.pi, keep_amplitudes=True, rng=np.random.default_rng(7)), t)
shift = abs(t[np.argmin(jp["R"])] - t[np.argmin(js["R"])])
shift = min(shift, T - shift) / T
print(f"TMBSV: R from {js['R_min']:.2f} to {js['R_max']:.2f}; the joint fluctuations fall by {js['joint']['ratio']:.0f}x "
      f"within {js['joint']['transition_as']:.0f} as")
print(f"independent arms: R from {ind['R'].min():.2f} to {ind['R'].max():.2f}; pump phase pi moves the silent point by {shift:.2f} T")

fig, ax = plt.subplots()
ax.plot(t / T, js["R"], label="TMBSV")
ax.plot(t / T, jp["R"], "--", label="TMBSV, pump phase $\\pi$")
ax.plot(t / T, ind["R"], label="independent arms")
ax.set(xlabel="time (driver cycles, crest at 0)", ylabel="$R = F_{joint}/(F_s + F_i)$",
       title="Joint fluctuations of the signal and idler trains")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## Checks
#
# The sampler's moments (within 2 %); the $g^{(2)}$ laws of section 2 (within 5 %, as in the validation record
# `shonfeld2026`); even-harmonic visibilities above 0.7 for TMBSV and below 0.05 for independent arms, with flat
# first-order lines; signal-idler Pearson above 0.95 against below 0.05, and odd lines anticorrelated; one supermode
# against two; and the joint suppression ($R < 0.3$ and $R > 1.6$; $|R - 1| < 0.1$ for independent arms; a shift
# of half a cycle with the pump phase).

# %%
assert abs(np.mean(np.abs(a_s) ** 2) / (np.sinh(r) ** 2 + 0.5) - 1) < 0.02
assert abs(abs(m_si) / (np.sinh(r) * np.cosh(r)) - 1) < 0.02 and abs(np.angle(m_si) - 0.7) < 0.02
for (M, corr), (g_first, g_even, law_even, law_first) in g2_rows.items():
    assert np.all(np.abs(g_first / law_first - 1) < 0.05)
    assert np.all(np.abs(g_even / law_even - 1) < 0.05)
assert np.allclose(g2_rows[(1, True)][2], 6.0) and np.allclose(g2_rows[(2, True)][2], 3.5)
assert osc[True][0].min() > 0.7 and osc[False][0].max() < 0.05 and osc[True][1].max() < 0.05
assert pearson[True][0] > 0.95 and abs(pearson[False][0]) < 0.05 and pearson[True][1] < -0.3
assert abs(schmidt[True] - 1) < 0.05 and abs(schmidt[False] - 2) < 0.1
assert js["R_min"] < 0.3 and js["R_max"] > 1.6 and np.all(np.abs(ind["R"] - 1) < 0.1) and abs(shift - 0.5) < 0.1
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - TMBSV perturbing harmonic generation writes its pair correlation into the spectrum: first-order lines copy
#   one arm each, and the even harmonics interfere two pathways that share the pair's locked phase.
# - $g^{(2)}$ of a single line does not reveal the lock; the delay oscillation of the even harmonics, the signal-idler
#   covariance (one supermode) and the joint suppression of the fluctuations in time do.
# - The model follows the Lewenstein dipole expanded in the weak fields; the preprint's experimental parameters are
#   not in the library, so the numbers are representative, not a reproduction.
# - Next: field fluctuations sampled in time, by electro-optic sampling ([3.7](07_electro_optic_sampling.ipynb)).
# - Related: BSV sources, [chapter 1](../01_bright_squeezed_vacuum/README.md); harmonic states,
#   [chapter 2](../02_quantum_hhg/README.md).
