# %% [markdown]
# The two arms of a twin beam hold the same number of photons in every shot, because each down-converted pair puts one
# photon into each arm. Each arm alone is thermal light with enormous excess noise, yet the *difference* of the two
# photon numbers is noiseless. The noise reduction factor $\mathrm{NRF} = \mathrm{Var}(N_1 - N_2)/\langle N_1 +
# N_2\rangle$ is 0 for ideal twin beams and $1 - \eta$ behind a detection efficiency $\eta$, whatever the brightness:
# the correlation survives at $10^{5}$ photons and beyond. This notebook uses that correlation four ways. It heralds
# sub-Poissonian light, it certifies macroscopic polarization entanglement, and it is the observable of atomic
# four-wave mixing and of the matter-wave twin beams that colliding Bose-Einstein condensates emit. The library treats
# all of them on the same Gaussian core, with different gain models, loss models and mode carriers.
#
# **You will learn**
# - the number-difference variance of a twin beam and its loss law $1 - \eta$, and why it is not quadrature squeezing;
# - heralded sub-Poissonian light: the conditional Fano factor and the efficiency a measurement implies
#   (Iskhakov et al., Opt. Lett. 41, 2149 (2016));
# - the Stokes-operator witness of macroscopic polarization entanglement and its brightness independence
#   (Iskhakov et al., Phys. Rev. Lett. 109, 150502 (2012));
# - atomic four-wave mixing (cascaded and seeded) and matter-wave twin beams on the `atom` carrier.
#
# Library modules used: `ultrafastq.atom_optics`, `ultrafastq.bsv_source`, `ultrafastq.gaussian_multimode`,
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
# ## 1. A noiseless difference behind noisy arms
#
# `atom_optics.number_difference_variance(state)` computes $\mathrm{Var}(n_a - n_b)$ of any two-mode Gaussian state
# exactly from its photon-number covariance, with the Poisson reference $\langle n_a\rangle + \langle n_b\rangle$;
# `noise_reduction_factor(state, efficiency)` first applies the detection loss. For a twin beam from
# `bsv_source.bogoliubov_evolve`, each arm has $\mathrm{Var}\,n = \bar n(\bar n + 1)$, a Fano factor of
# $\bar n + 1$, while the difference has none; behind a loss the NRF is exactly $1 - \eta$, independent of the gain.
# Two independent thermal beams of the same brightness would give an NRF of $1 + \eta\bar n$.
#
# The twin beam of the middle row of the table below, $r = 2$, as a setup: one pair of modes from down-conversion
# (Schmidt number 1), each arm on its own detector at the efficiencies of the table. `noise_reduction_factor` models
# the detectors: it applies their loss and forms the difference of the two counts.

# %%
counter = "ultrafastq.atom_optics.noise_reduction_factor"
arms = [viz.arm(viz.modelled(f"detector {a}", by=counter, glyph="photodiode", takes=("quantum",), gives=("signal",),
                             efficiency=(0.9, 0.5, 0.2))) for a in "ab"]
viz.setup(viz.sources.pdc(2.0, n_modes=1), arms)

# %%
from ultrafastq.atom_optics import noise_reduction_factor, number_difference_variance
from ultrafastq.bsv_source import bogoliubov_evolve
from ultrafastq.gaussian_multimode import intensity_covariance

print(f"{'r':>4s} {'n per arm':>10s} {'Fano of one arm':>16s} {'Var(n_a - n_b)':>15s} " +
      " ".join(f"{'NRF eta=' + str(e):>11s}" for e in (0.9, 0.5, 0.2)))
nrf_rows = []
for r in (0.5, 2.0, 5.0):
    tb = bogoliubov_evolve(np.array([r]), kind="twin_beam")
    n = tb.mean_photon_numbers()[0]
    fano_arm = intensity_covariance(tb)[0, 0] / n
    diff = number_difference_variance(tb)
    nrfs = [noise_reduction_factor(tb, e)["nrf"] for e in (0.9, 0.5, 0.2)]
    nrf_rows.append((r, n, fano_arm, diff["variance"], nrfs))
    print(f"{r:4.1f} {n:10.4g} {fano_arm:16.4g} {diff['variance']:15.2e} " + " ".join(f"{x:11.6f}" for x in nrfs))

# %% [markdown]
# ## 2. Heralded sub-Poissonian light
#
# Counting the photons of one arm tells you how many the other holds; conditioning on the count narrows the other arm's
# distribution. With $M$ modes, $N$ photons per arm and herald efficiency $\eta$, the conditional Fano factor is
# $$F = (1 - \eta)\,\frac{1 + \eta + 2\eta a}{1 + \eta a}, \qquad a = N/M,$$
# zero for a perfect herald, one without a herald, and never below the loss bound $1 - \eta$ (`heralded_fano`). For
# bright beams ($a \gg 1$) it tends to $2(1 - \eta)$: the heralded beam is sub-Poissonian only for $\eta > 1/2$.
# Iskhakov et al. measured $F = 0.63 \pm 0.01$ on $6.3\times10^5$ photons from a source with 7.8 dB of twin-beam noise
# reduction. Inverting the model gives the effective heralding efficiency, which lies below the efficiency the noise
# reduction alone implies ($1 - 10^{-0.78}$); the gap is the mode mismatch between herald and heralded beam. The model
# detects both arms with the same efficiency, so at a low efficiency the excess noise of the detected light wins and
# $F$ first rises above one before the herald takes over.

# %%
from ultrafastq.benchmarks.datasets import get_benchmark
from ultrafastq.bsv_source import heralded_fano, heralding_scan
from ultrafastq.bsv_source.heralded import infer_heralding_efficiency

isk16 = get_benchmark("iskhakov2016")
q16 = {k: v["value"] for k, v in isk16.quantities.items()}
print(f"{isk16.reference}: {q16}")
N_h, M_h = q16["photons_per_pulse"], 1000.0
limits = (heralded_fano(N_h, M_h, 1.0)["fano"], heralded_fano(N_h, M_h, 0.0)["fano"])
print(f"F(perfect herald) = {limits[0]:.1e},  F(no herald) = {limits[1]:.3f}")
eta_h = infer_heralding_efficiency(q16["fano_factor"], n_photons=N_h, n_modes=M_h)["eta_herald"]
eta_nrf = 1 - 10 ** (-q16["twin_beam_nrf_db"] / 10)
print(f"measured F = {q16['fano_factor']} -> effective herald efficiency {eta_h:.3f};  from the 7.8 dB noise reduction: "
      f"{eta_nrf:.3f}")

etas = np.linspace(0.02, 0.99, 50)
fig, ax = plt.subplots()
scans = {}
for a in (0.1, 1.0, 630.0):
    sc = heralding_scan(a * M_h, M_h, etas)
    scans[a] = sc
    ax.plot(etas, sc["fano"], label=f"N/M = {a:g}")
ax.plot(etas, 1 - etas, "k:", label=r"loss bound $1-\eta$")
ax.plot([eta_h], [q16["fano_factor"]], "o", color="C3", label="Iskhakov et al. 2016 (inferred efficiency)")
ax.axhline(1.0, color="gray", lw=0.8)
ax.set(xlabel=r"herald efficiency $\eta$", ylabel="conditional Fano factor", title="heralded sub-Poissonian light")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 3. Macroscopic polarization entanglement
#
# Put the twin beams into two orthogonal polarizations of one beam. The Stokes operators are $S_0 = n_a + n_b$ and
# $S_1 = n_a - n_b$, so the twin-beam correlation makes $\mathrm{Var}(S_1)/\langle S_0\rangle = 1 - \eta$: sub-shot-noise
# Stokes fluctuations, the variance witness of polarization entanglement. Two independent beams of the same brightness
# give $1 + \eta\bar n/M$. The witness does not degrade as the beam gets brighter: the number of entangled photons
# grows with the squeezing while the log-negativity of the pair, $2r/\ln 2$ without loss, saturates at
# $-\log_2(1 - \eta)$ behind a loss (`polarization_log_negativity`, `brightness_scan`). This certifies photon-number
# correlation, not a Bell violation.

# %%
from ultrafastq.bsv_source import brightness_scan, polarization_log_negativity, stokes_entanglement_witness

isk12 = get_benchmark("iskhakov2012")
w = stokes_entanglement_witness(isk12.quantities["photons_per_pulse"]["value"], eta=0.8, modes=1.0)
print(f"{isk12.reference}: {isk12.quantities['photons_per_pulse']['value']:.0e} photons, efficiency 0.8:")
print(f"  twin-beam NRF {w['nrf']:.3f} ({w['margin_db']:.2f} dB below shot noise), independent beams "
      f"{w['nrf_classical']:.3g}; certified: {w['certified']}")
scan = brightness_scan([0.5, 1.0, 2.0, 3.0, 5.0], eta=0.9)
print(f"brightness scan at eta = 0.9: photons {np.round(scan['photons'], 1)}, NRF {scan['nrf'].round(6)}")
print(f"  log-negativity {scan['log_negativity'].round(4)} -> saturation -log2(0.1) = {-np.log2(0.1):.4f}")
lossless = polarization_log_negativity(2.0, eta=1.0)
print(f"r = 2 without loss: E_N = {lossless['log_negativity']:.4f} = 2r/ln 2 = "
      f"{lossless['log_negativity_lossless_closed_form']:.4f}")

# %% [markdown]
# ## 4. Atoms: four-wave mixing and colliding condensates
#
# The same pair-production physics appears with atoms. Double-$\Lambda$ four-wave mixing in a hot rubidium vapour
# makes twin beams of light (probe and conjugate); `FourWaveMixingSource` uses a phenomenological single-mode gain law,
# $\cosh^2 r = 1 + \mathrm{OD}\,\Omega^2/[4(\Delta^2 + \Omega^2)]$, with named presets. Cascading stages multiplies the
# Bogoliubov coefficients, so the squeezing adds. Seeding both arms with equal bright coherent beams makes the
# intensity difference read the squeezed quadrature combination, and the NRF tends to $e^{-2r}$. Colliding
# condensates emit pairs of atoms with opposite momenta $\pm k$; `MatterWaveTwinBeams` gives them the Bogoliubov gain
# $r = g\rho\,t$ (the condensate's mean-field energy $g\rho$ creates the pairs) on the `atom` mode carrier, and the
# detection efficiency plays the role of the optical loss.
# What matter-wave experiments report is the number-difference variance; `light_atom_dictionary` records the
# correspondence and the one entry that does not carry over.

# %%
from ultrafastq.atom_optics import FourWaveMixingSource, MatterWaveTwinBeams, light_atom_dictionary

fwm = FourWaveMixingSource.preset("rb85_d1")
r_f = fwm.gain_parameter()
print(f"{fwm}: r = {r_f:.4f}, gain cosh^2 r = {np.cosh(r_f) ** 2:.3f}")
print(f"  intensity-difference squeezing at 90 % detection: {fwm.intensity_difference_squeezing_db(0.9):.2f} dB")
two = fwm.cascaded(2)
print(f"  two cascaded stages: E_N = {two.log_negativity([0]):.4f} (one stage {fwm.state().log_negativity([0]):.4f})")
for seed in (3.0, 30.0, 300.0):
    nrf_seeded = number_difference_variance(fwm.dual_seeded(seed, seed))["nrf"]
    print(f"  equal seeds of amplitude {seed:5.0f}: NRF = {nrf_seeded:.5f}  (e^-2r = {np.exp(-2 * r_f):.5f})")

atoms = MatterWaveTwinBeams(collision_coupling=0.2, density=2.0, time=2.5)
r_a = atoms.gain_parameter()
st_atoms = atoms.state()
st_light = bogoliubov_evolve(np.array([r_a]), kind="twin_beam")
print(f"\nmatter waves: r = g rho t = {r_a:.3f}; modes {[m.carrier + ' ' + str(m.label) for m in st_atoms.modes]}")
print(f"  atoms per mode {st_atoms.mean_photon_numbers().round(4)}, Var(n_+k - n_-k) = "
      f"{number_difference_variance(st_atoms)['variance']:.1e}, NRF at 50 % detection "
      f"{noise_reduction_factor(st_atoms, 0.5)['nrf']:.4f}")
print(f"  same covariance as the photonic twin beam of equal gain: {np.allclose(st_atoms.cov, st_light.cov, atol=1e-12)}")
for key, entry in light_atom_dictionary().items():
    print(f"  {key:19s} light: {entry['light']:42s} atoms: {entry['atoms']}")

# %% [markdown]
# The two atomic sources as their cards: the four-wave-mixing preset with the gain and the difference squeezing it
# computes, and the colliding condensates with $r = g\rho\,t = 1$.

# %%
display(viz.draw(fwm), viz.draw(atoms))

# %% [markdown]
# ## Checks
#
# The twin-beam difference is noiseless and its NRF is $1 - \eta$ at every gain while each arm has a Fano factor of
# $\bar n + 1$; the heralded Fano factor has its limits, respects the loss bound and tends to $2(1 - \eta)$ for bright
# beams, and the inferred efficiency lies below the noise-reduction value; the Stokes witness is $1 - \eta$ at every
# brightness with a saturating log-negativity; cascading doubles the entanglement, bright seeds give $e^{-2r}$; and the
# matter-wave state is the photonic twin beam on another carrier.

# %%
for r, n, fano_arm, var_diff, nrfs in nrf_rows:
    assert abs(fano_arm - (n + 1)) < 1e-8 * (n + 1) and abs(var_diff) < 1e-8 * n
    assert np.allclose(nrfs, [0.1, 0.5, 0.8], atol=1e-9)
assert limits[0] < 1e-9 and abs(limits[1] - 1) < 1e-9
for a, sc in scans.items():
    assert sc["above_bound"] and np.all(np.diff(sc["fano"][etas >= 0.3]) < 0)
assert abs(scans[630.0]["fano"][25] / (2 * (1 - etas[25])) - 1) < 0.01
assert 0.5 < eta_h < eta_nrf and abs(heralded_fano(N_h, M_h, eta_h)["fano"] - 0.63) < 1e-9
assert abs(w["nrf"] - 0.2) < 1e-12 and w["nrf_classical"] > 1e3 and w["certified"]
assert np.allclose(scan["nrf"], 0.1, atol=1e-12) and np.all(np.diff(scan["photons"]) > 0)
assert np.all(np.diff(scan["log_negativity"]) > 0) and scan["log_negativity"][-1] < -np.log2(0.1)
assert abs(lossless["log_negativity"] - 4.0 / np.log(2)) < 1e-12
assert abs(fwm.intensity_difference_squeezing_db(0.9) + 10.0) < 1e-9
assert abs(two.log_negativity([0]) - 2 * fwm.state().log_negativity([0])) < 1e-9
assert abs(number_difference_variance(fwm.dual_seeded(300.0, 300.0))["nrf"] / np.exp(-2 * r_f) - 1) < 1e-3
assert np.allclose(st_atoms.cov, st_light.cov, atol=1e-12) and st_atoms.modes[0].carrier == "atom"
assert abs(noise_reduction_factor(st_atoms, 0.5)["nrf"] - 0.5) < 1e-9
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - The photon-number difference of twin beams is noiseless; behind loss its noise reduction factor is $1 - \eta$ at
#   any brightness.
# - Heralding on one arm makes the other sub-Poissonian when the herald efficiency exceeds one half (bright beams);
#   a measured Fano factor turns into an effective efficiency.
# - The Stokes variance witness certifies macroscopic polarization entanglement and does not weaken with brightness.
# - Atomic four-wave mixing and colliding condensates make the same states on other carriers; matter-wave experiments
#   report the number-difference variance, which is not two-quadrature squeezing.
# - Next: shaping the source itself ([1.12](12_source_engineering.ipynb)). Twin-beam correlations as a detection
#   resource: [chapter 7](../07_detection_inference_evidence/README.md).
