# %% [markdown]
# High-harmonic generation (HHG) is usually driven by a laser in a coherent state, whose field is, to an excellent
# approximation, classical. A *quantum* driver changes the picture: bright squeezed vacuum (BSV) or thermal light
# fluctuates from shot to shot, so the atom sees a different peak intensity in every pulse. When the driver holds many
# photons and the medium responds to the instantaneous field, the emitted spectrum is the average of classical spectra
# over the driver's intensity law $P(I)$ (Gorlach et al., Nat. Phys. 19, 1689 (2023)):
#
# $$S_q(\Omega) = \int dI\, P(I)\, S_{\rm cl}(\Omega; I).$$
#
# For a coherent state $P(I) \to \delta(I - \bar I)$ and the classical spectrum is recovered exactly. Single-mode BSV
# has a heavy-tailed law, a $\chi^2$ distribution with one degree of freedom,
# $P(I) \propto I^{-1/2} e^{-I/2\bar I}$, and its rare strong shots emit harmonics far beyond the classical cutoff.
# HHG driven by BSV was first observed, in solids, by Rasputnyi et al., Nat. Phys. 20, 1960 (2024).
#
# The average neglects driver-harmonic entanglement (the subject of notebook 2.3) and assumes one temporal mode and an
# observable that does not depend on the driver's phase (a photon-counting spectrum). It is exact for drivers with a
# positive Glauber-Sudarshan $P$ function (coherent and thermal light) and holds in the bright limit for squeezed light.
#
# **You will learn**
# - the intensity laws of coherent, thermal and $M$-mode bright squeezed vacuum, and their $g^{(2)} = 1, 2, 1 + 2/M$;
# - how `run_experiment` averages a medium's response over a driver, and what its `validity` field says;
# - how much a fluctuating driver raises and extends the spectrum, and how depletion clamps its strongest shots;
# - why the heavy tail needs enough shots, and how to check the convergence;
# - that the same ensemble runs unchanged with a time-dependent Schrödinger equation (TDSE) atom in place of the
#   strong-field approximation (SFA).
#
# Library modules used: `ultrafastq.states`, `ultrafastq.drivers`, `ultrafastq.media`, `ultrafastq.experiment`,
# `ultrafastq.semiclassical.sfa`, `ultrafastq.utils`, `ultrafastq.viz`.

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
# The experiment of this notebook as a setup: single-mode BSV at a mean intensity of $1.5\times10^{14}$ W/cm² and
# 800 nm, 8 cycles, driving a dilute argon jet ($I_p = 15.76$ eV), whose spectrum the strong-field approximation
# computes shot by shot (section 6 puts a TDSE atom in the jet's place).

# %%
from ultrafastq.drivers.sources import BSVDriver
from ultrafastq.media import GasJet

viz.setup(BSVDriver(n_modes=1), GasJet(Ip=0.579),
          run=dict(mean_intensity_wcm2=1.5e14, wavelength_nm=800.0, n_cycles=8))

# %% [markdown]
# ## 1. The driver's intensity statistics
#
# `states.intensity_distribution(kind, mean, n_modes)` returns the law of the cycle-averaged intensity in units of
# its mean. A thermal mode has an exponential law ($g^{(2)} = 2$); single-mode BSV the $\chi^2_1$ law
# ($g^{(2)} = 3$); BSV with $M$ Schmidt modes a gamma law of shape $M/2$ ($g^{(2)} = 1 + 2/M$), which narrows towards
# the coherent limit as $M$ grows. Here $g^{(2)} = \langle I^2\rangle / \langle I\rangle^2$ is the intensity
# correlation, and the probability of a shot above three times the mean measures the tail.

# %%
from ultrafastq.states import intensity_distribution

laws = {"thermal": ("thermal", 1), "BSV, M = 1": ("bsv", 1), "BSV, M = 8": ("bsv", 8)}
expected_g2 = {"thermal": 2.0, "BSV, M = 1": 3.0, "BSV, M = 8": 1.0 + 2.0 / 8}
moments = {}
print(f"{'driver':12s} {'norm':>7s} {'<I>':>7s} {'g2':>7s} {'closed form':>11s} {'P(I > 3<I>)':>12s}")
for label, (kind, M) in laws.items():
    I, P = intensity_distribution(kind, 1.0, n_modes=M, n_points=4000, i_max_factor=20.0)
    norm, mean = np.trapezoid(P, I), np.trapezoid(I * P, I)
    g2 = np.trapezoid(I**2 * P, I) / mean**2
    tail = np.trapezoid(np.where(I > 3.0, P, 0.0), I)
    moments[label] = {"I": I, "P": P, "norm": norm, "mean": mean, "g2": g2, "tail": tail}
    print(f"{label:12s} {norm:7.4f} {mean:7.4f} {g2:7.3f} {expected_g2[label]:11.3f} {tail:12.4f}")

# %% [markdown]
# The three laws, drawn by the `intensity_law` view from `intensity_distribution` on the grid of the table (4000
# points up to 20 times the mean), with coherent light as the line at the mean; its badge reads "caution" because
# the gamma laws of BSV are the bright limit of its photon-number law, while thermal light's is exact.

# %%
viz.mechanism(name="intensity_law", modes=(1, 8), thermal=True, log=True, x_max=10.0, y_min=1e-5, y_max=20.0,
              i_max=20.0, n_points=4000)

# %% [markdown]
# ## 2. The classical single-atom spectrum
#
# The medium is a dilute argon jet ($I_p = 15.76$ eV, or 0.579 in atomic units, a.u.) in the SFA (the Lewenstein
# model) with ground-state depletion by ADK tunnelling rates (Ammosov, Delone and Krainov), `media.GasJet`. The
# driver is an 800 nm, eight-cycle $\sin^2$ pulse at a mean intensity of $1.5\times10^{14}$ W/cm². A coherent driver gives one node of the
# ensemble at the mean intensity. The plateau end (`cutoff_knee`, a two-segment fit of the log spectrum) lies within
# about 10 % of the three-step law $I_p + 3.17\,U_p$.

# %%
from ultrafastq.drivers.sources import BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.semiclassical.sfa import cutoff_energy
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
Ip_ar = 0.579
jet = GasJet(Ip=Ip_ar)                       # depletion=True, rate_model="adk" by default
pulse = dict(n_cycles=8, pts_per_cycle=200)  # 200 points per cycle resolve harmonics up to order 100

coh = run_experiment(CoherentDriver(), jet, E0, omega, n_samples=1, **pulse)
law = cutoff_energy(Ip_ar, E0, omega) / omega
print(f"three-step law I_p + 3.17 U_p : H{law:.1f}")
print(f"plateau knee of the spectrum  : H{coh['cutoff_knee']:.1f} ({100 * (coh['cutoff_knee'] / law - 1):+.0f} %)")
print(f"ionization at the mean shot   : {coh['ionization_fraction']:.4f}")
print(f"validity                      : {coh['validity']['status']} -- {coh['validity']['notes'][0]}")

# %% [markdown]
# The mechanism behind that law, drawn by the `three_step` view for the jet's argon at the mean intensity and
# 800 nm: the field-bent potential with the tunnel exit, the return energy against the birth phase with its maximum at
# $3.17\,U_p$, and the trajectories. Its badge reads "caution": the Keldysh parameter, 0.94, lies within 10 % of 1,
# where tunnelling gives way to multiphoton ionization.

# %%
viz.mechanism(jet, "three_step", intensity_wcm2=1.5e14, omega=omega)

# %% [markdown]
# ## 3. Ensemble spectra of quantum drivers
#
# `run_experiment(driver, medium, mean_E0, omega, n_samples)` places `n_samples` equal-probability nodes on the
# cumulative distribution of the driver's intensity law, runs the medium once per node and averages the spectra (the
# photon-counting spectrum $\langle|D|^2\rangle$). Its `validity` field states whether the average is exact for this
# driver. We compare a thermal driver and BSV with one, four and 32 Schmidt modes, all at the same mean intensity.
# Each result also carries the end of its spectrum, 25 dB below the plateau (`cutoff`), with the flag
# `cutoff_at_range_end` when that end sits at the top of the computed range (H100 at 200 points per cycle).

# %%
drivers = {"thermal": ThermalDriver(), "BSV, M = 1": BSVDriver(n_modes=1),
           "BSV, M = 4": BSVDriver(n_modes=4), "BSV, M = 32": BSVDriver(n_modes=32)}
ens = {}
for label, drv in drivers.items():
    ens[label] = run_experiment(drv, jet, E0, omega, n_samples=48, **pulse)
    r = ens[label]
    print(f"{label:12s} validity: {r['validity']['status']:12s} mean ionization {r['ionization_fraction']:.3f}"
          f"   ({r['validity']['notes'][0][:60]}...)")
print(f"\n-25 dB end: coherent H{coh['cutoff']:.1f}; " + "; ".join(
    f"{k} H{r['cutoff']:.1f}" + (" (top of the range)" if r["cutoff_at_range_end"] else "") for k, r in ens.items()))

# %% [markdown]
# The single-mode BSV run as its result view: the run's strip, its ensemble spectrum against the coherent drive at
# the same mean intensity with the coherent knee marked, and its 48 nodes with their weights against their
# intensity. The badge reads "outside validity" (✕): beside the bright limit, the validity `run_experiment` states
# for squeezed light, the run's own nodes are checked, and the strongest reaches 4.0 times argon's
# barrier-suppression intensity, where the strong-field approximation fails. The notes say that the ensemble's
# fall-off does not reach −25 dB below its plateau by H100, the end of the computed range, so no knee or end is marked
# for it.

# %%
viz.draw(ens["BSV, M = 1"])

# %% [markdown]
# The spectra below are normalized to their mean over H11-H21, the low plateau, so that only their shapes are
# compared. Every fluctuating driver keeps a plateau well past the coherent cutoff.

# %%
h = coh["harmonics"]
band = (h >= 11) & (h <= 21)
fig, ax = plt.subplots()
ax.semilogy(h, coh["spectrum"] / coh["spectrum"][band].mean(), color="k", lw=1.2, label="coherent")
for label, r in ens.items():
    ax.semilogy(r["harmonics"], r["spectrum"] / r["spectrum"][band].mean(), lw=0.9, label=label)
ax.axvline(law, color="gray", ls=":", label=r"$I_p + 3.17\,U_p$ at $\bar I$")
ax.set(xlim=(5, 100), ylim=(1e-12, 1e2), xlabel="harmonic order", ylabel="normalized spectrum",
       title=r"Argon at $\bar I = 1.5\times10^{14}$ W/cm$^2$")
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()

# %% [markdown]
# The −25 dB end of thermal light and of single-mode BSV lies at the top of the computed range, which the flag
# reports: there the value marks the range, not the end of their spectra. So we compare the spectra at fixed orders.
# A number per driver: the spectrum at a mid-plateau order (H21) and at an order at the end of the coherent plateau
# (H35), each divided by the coherent spectrum at the same mean intensity.
#
# The excess is not monotonic in the number of Schmidt modes. Single-mode BSV has many nearly empty shots (the law
# diverges as $I^{-1/2}$) and its strongest shots saturate: they ionize the ground state on the rising edge of the
# pulse, so their peak intensity is never used. Four modes have fewer idle shots and lose less to saturation. Even 32
# modes, a 25 % spread of the intensity ($\sqrt{2/M}$), leave a several-fold excess, because the plateau yield grows as
# a high power of the intensity (that of the tunnelling rate). The coherent limit is reached only as $M \to \infty$.

# %%
def ratio_to_coherent(r, q):
    return float(np.interp(q, r["harmonics"], r["spectrum"]) / np.interp(q, h, coh["spectrum"]))


print(f"{'driver':12s} {'S/S_coh at H21':>15s} {'S/S_coh at H35':>15s}")
excess = {}
for label, r in ens.items():
    excess[label] = (ratio_to_coherent(r, 21), ratio_to_coherent(r, 35))
    print(f"{label:12s} {excess[label][0]:15.3g} {excess[label][1]:15.3g}")

# %% [markdown]
# ## 4. Depletion clamps the tail, and the validity field says so
#
# Switching depletion off (`GasJet(depletion=False)`, the undepleted Lewenstein model) lets every BSV shot radiate
# from its full peak intensity, also the shots that would have emptied the ground state long before. The excess then
# grows by an order of magnitude, an artefact of the model. The `validity` notes of `run_experiment` flag it.

# %%
undepleted = GasJet(Ip=Ip_ar, depletion=False)
coh_u = run_experiment(CoherentDriver(), undepleted, E0, omega, n_samples=1, **pulse)
bsv_u = run_experiment(BSVDriver(n_modes=1), undepleted, E0, omega, n_samples=48, **pulse)
excess_u = np.interp(21, bsv_u["harmonics"], bsv_u["spectrum"]) / np.interp(21, h, coh_u["spectrum"])
print(f"BSV (M = 1) excess at H21: {excess['BSV, M = 1'][0]:.1f} with depletion, {excess_u:.1f} without")
for note in bsv_u["validity"]["notes"]:
    print("validity note:", note)

# %% [markdown]
# Why depletion matters: the `depletion` view at a shot three times the mean intensity, the tail measure of section
# 1, in the same eight-cycle pulse. With the jet's ADK rate 82 % of the ground state is ionized, most of it on the
# rising edge, against 0.8 % at the mean. Its badge reads "outside validity": that shot's peak field exceeds argon's
# barrier-suppression field, where the ADK rate leaves its regime, and so do the strongest nodes of the BSV
# ensemble.

# %%
viz.mechanism(jet, "depletion", intensity_wcm2=3 * 1.5e14, omega=omega, n_cycles=8)

# %% [markdown]
# The undepleted run as its result view: the same 48 nodes radiate from their full peak intensity, and the notes
# under the figure carry the warning of the validity field, a response without depletion above saturation; the badge
# reads "outside validity", as above.

# %%
viz.draw(bsv_u)

# %% [markdown]
# ## 5. The heavy tail needs enough shots
#
# The strongest shots of single-mode BSV are rare, and they carry the far end of the spectrum. With equal-probability
# nodes, the last node sits at the quantile $1 - 1/(2n)$, so the reach of the ensemble grows with the number of nodes
# $n$. A number is worth quoting only once it no longer moves with $n$: from 48 to 96 nodes the H21 ratio changes by a
# few per cent, the H35 ratio by about 13 %, and orders further out need still more shots (the harmonic-state
# direction's certified
# answer, notebook 2.14, uses 128 samples for H19).

# %%
conv = {}
for n in (24, 48, 96):
    r = ens["BSV, M = 1"] if n == 48 else run_experiment(BSVDriver(n_modes=1), jet, E0, omega, n_samples=n, **pulse)
    conv[n] = (ratio_to_coherent(r, 21), ratio_to_coherent(r, 35))
    print(f"n = {n:3d} nodes: S/S_coh = {conv[n][0]:6.2f} at H21, {conv[n][1]:6.1f} at H35")

# %% [markdown]
# ## 6. Swapping the medium: a TDSE atom in the same ensemble
#
# The ensemble machinery does not care how a single shot is computed. `media.tdse1d.TDSEAtom1D` solves the
# one-dimensional TDSE of a soft-core atom ($V = -1/\sqrt{x^2 + 2}$, $I_p = 0.5$ a.u.) on a grid and is a drop-in
# medium. Here it runs a four-cycle pulse at $10^{14}$ W/cm² under a coherent driver and under single-mode BSV (16
# nodes). The TDSE includes rescattering, depletion and the Coulomb potential exactly in one dimension; production runs
# would use more nodes and longer pulses.

# %%
from ultrafastq.media.tdse1d import TDSEAtom1D

atom = TDSEAtom1D(x_max=150.0, n_x=1024, dt=0.1)
E0_h = intensity_wcm2_to_E0_au(1.0e14)
short = dict(n_cycles=4, pts_per_cycle=120)
tdse_coh = run_experiment(CoherentDriver(), atom, E0_h, omega, n_samples=1, **short)
tdse_bsv = run_experiment(BSVDriver(n_modes=1), atom, E0_h, omega, n_samples=16, **short)
law_h = cutoff_energy(atom.Ip, E0_h, omega) / omega
print(f"1D atom: I_p = {atom.Ip:.6f} a.u., cutoff law H{law_h:.1f}, coherent knee H{tdse_coh['cutoff_knee']:.1f}")
print(f"validity: coherent {tdse_coh['validity']['status']}, BSV {tdse_bsv['validity']['status']}")
print(f"mean ionization: coherent {tdse_coh['ionization_fraction']:.4f}, BSV {tdse_bsv['ionization_fraction']:.4f}")
tdse_excess = np.interp(27, tdse_bsv["harmonics"], tdse_bsv["spectrum"]) / np.interp(27, tdse_coh["harmonics"], tdse_coh["spectrum"])
print(f"BSV excess at H27 (just beyond the coherent knee): {tdse_excess:.3g}")

# %% [markdown]
# The BSV run of the TDSE atom as its result view: the strip names the swapped medium, and the spectrum is drawn
# against the coherent drive at the same mean intensity, which the run carries as its classical spectrum (equal to
# the coherent run's). The notes add that the ensemble's fall-off does not reach −25 dB by H60, the end of the
# computed range (no knee is marked for it), and that its knee and end rest on the strongest of only 16 nodes, which
# a production run would raise. The badge reads "bright limit": the TDSE atom solves the electron's motion beyond
# barrier suppression, so the run's nodes are checked against no barrier-suppression limit.

# %%
viz.draw(tdse_bsv)

# %% [markdown]
# ## Checks
#
# The intensity laws against their closed forms; the coherent driver against the classical spectrum (one node, the
# identity of the analytic limit) for both media; the validity statuses and the depletion warning; the plateau knee
# against the three-step law; the flag of the −25 dB ends that sit at the top of the range; the excess of the
# fluctuating drivers; the clamp by depletion; and the convergence of the plateau ratio in the number of nodes.

# %%
for label, m in moments.items():
    assert abs(m["norm"] - 1) < 1e-3 and abs(m["mean"] - 1) < 2e-3
    assert abs(m["g2"] / expected_g2[label] - 1) < 0.01, label
assert moments["BSV, M = 1"]["tail"] > moments["thermal"]["tail"] > moments["BSV, M = 8"]["tail"]
assert np.array_equal(coh["spectrum"], coh["classical_spectrum"])
assert np.array_equal(tdse_coh["spectrum"], tdse_coh["classical_spectrum"])
assert coh["validity"]["status"] == "exact" and ens["thermal"]["validity"]["status"] == "exact"
assert all(ens[k]["validity"]["status"] == "bright-limit" for k in ens if k.startswith("BSV"))
assert any("without depletion" in note for note in bsv_u["validity"]["notes"])
assert abs(coh["cutoff_knee"] / law - 1) < 0.15 and not coh["cutoff_at_range_end"]
assert ens["thermal"]["cutoff_at_range_end"] and ens["BSV, M = 1"]["cutoff_at_range_end"]
assert not ens["BSV, M = 32"]["cutoff_at_range_end"] and ens["BSV, M = 32"]["cutoff"] < 0.6 * h.max()
assert all(excess[k][0] > 3 and excess[k][1] > 20 for k in ("thermal", "BSV, M = 1", "BSV, M = 4"))
assert excess["BSV, M = 32"][0] < min(excess["BSV, M = 1"][0], excess["BSV, M = 4"][0])
assert excess_u > 5 * excess["BSV, M = 1"][0]
assert abs(conv[96][0] / conv[48][0] - 1) < 0.1
assert abs(atom.Ip - 0.5) < 1e-6 and abs(tdse_coh["cutoff_knee"] / law_h - 1) < 0.25
assert np.allclose(tdse_bsv["classical_spectrum"], tdse_coh["spectrum"], rtol=1e-12, atol=0)
assert tdse_excess > 10
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A quantum driver enters HHG, in the bright limit, through its intensity law: the spectrum is the average of
#   classical spectra over $P(I)$. `run_experiment` does the average and says whether it is exact for the driver.
# - Thermal light and BSV raise the spectrum and extend its plateau; depletion clamps the strongest shots, so the excess
#   is not monotonic in the number of Schmidt modes, and the coherent limit returns only as $M \to \infty$.
# - Switching depletion off overstates the BSV excess by an order of magnitude; the `validity` notes flag it.
# - The far end of a heavy-tailed ensemble is carried by rare shots: check convergence in the number of nodes before
#   quoting it.
# - Any medium plugs into the same average: the SFA jet, a TDSE atom, a solid
#   ([chapter 4](../04_solids_and_quantum_materials/README.md)).
# - Next: how far the cutoff moves, how it fluctuates from shot to shot, and the photon-statistics force
#   ([2.2](02_bsv_cutoff_and_force.ipynb)). The
#   generation of BSV itself is the subject of [chapter 1](../01_bright_squeezed_vacuum/README.md); the macroscopic
#   jet and its phase matching that of [chapter 5](../05_propagation_and_decoherence/README.md).
