# %% [markdown]
# At intensities above $10^{18}$ W/cm² the electrons of a solid-density plasma surface oscillate at relativistic
# speeds. The strength of the field is measured by the normalized vector potential $a_0 = eE_0/m_ec\omega$
# ($a_0 \approx 0.855\,\lambda[\mu{\rm m}]\sqrt{I/10^{18}\,{\rm W/cm^2}}$ for linear polarization): $a_0 > 1$ is the
# relativistic regime. Such a surface reflects the laser as a moving mirror and emits harmonics by three mechanisms:
# the **relativistic oscillating mirror** (ROM, power law $n^{-8/3}$ up to $\sqrt{8\alpha_t}\gamma^3$; Baeva, Gordienko
# and Pukhov, PRE 74, 046404 (2006)), **coherent synchrotron emission** (CSE, an Airy-type spectrum; an der Brügge and
# Pukhov, Phys. Plasmas 17, 033110 (2010)) and, below $a_0 = 1$, **coherent wake emission** (CWE, a comb that stops at
# the plasma frequency of the densest layer, $\sqrt{n_{\max}/n_c}$; Quéré et al., PRL 96, 125004 (2006)). Underdense
# plasma is a nonlinear medium for quantum light as well: relativistic four-wave mixing creates entangled photon pairs,
# and stimulated Raman scattering on plasma waves can squeeze the light strongly.
#
# The library's plasma layer (`ultrafastq.media.plasma`) consists of **closed-form models** from these papers: no
# particle-in-cell simulation. They give the scalings, the cutoffs and the rates, and they compose with the quantum
# drivers of the library.
#
# **You will learn**
# - the ROM, CSE and CWE spectra and their cutoff laws, and when each applies;
# - how a bright-squeezed-vacuum driver changes the harmonics of a plasma mirror;
# - the pair rates of relativistic four-wave mixing and the squeezing of stimulated Raman scattering, with their limits.
#
# Library modules used: `ultrafastq.media.plasma` (through `ultrafastq.media`), `ultrafastq.experiment`,
# `ultrafastq.drivers`, `ultrafastq.viz`.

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
# ## 1. The relativistic oscillating mirror
#
# `PlasmaMirror(density_ratio, mechanism)` is a medium whose `spectrum(E0, omega)` returns the harmonic orders and the
# normalized spectrum. Its field amplitude is $a_0$ itself (`a0_per_field = 1`, the default). The surface's peak
# Lorentz factor is $\gamma = \sqrt{1 + a_0^2}$ and the ROM cutoff order $n_c = \sqrt{8\alpha_t}\,\gamma^3$
# (`rom_cutoff_order`, $\alpha_t = 1$ by default): it grows as $a_0^3$, much faster than the $4\gamma^2$ of a mirror
# moving at constant speed.

# %%
from ultrafastq.media import PlasmaMirror, gamma_max_surface, rom_cutoff_order
from ultrafastq.utils import wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
rom = PlasmaMirror(mechanism="rom")
cse = PlasmaMirror(mechanism="cse")
spectra, slopes = {}, {}
for a0 in (2.0, 4.0, 8.0):
    n, S = rom.spectrum(a0, omega)
    nc = rom_cutoff_order(a0)
    sel = (n > 2) & (n < 0.5 * nc)
    slopes[a0] = float(np.polyfit(np.log(n[sel]), np.log(S[sel]), 1)[0])
    spectra[a0] = (n, S)
    print(f"a0 = {a0:3.0f}: gamma = {gamma_max_surface(a0):.2f}, ROM cutoff order {nc:7.1f}, "
          f"power-law exponent on the plateau {slopes[a0]:.4f} (BGP: -8/3 = {-8 / 3:.4f})")
print(f"cutoff ratio a0 = 8 over a0 = 4: {rom_cutoff_order(8.0) / rom_cutoff_order(4.0):.3f}, "
      f"(gamma ratio)^3 = {(gamma_max_surface(8.0) / gamma_max_surface(4.0)) ** 3:.3f}")

# %% [markdown]
# The experiment of section 3 as a setup: single-mode BSV of mean $a_0 = 3$ at 800 nm on this section's ROM mirror,
# `PlasmaMirror(mechanism="rom")` at 400 times the critical density. The mirror takes $a_0$ itself as its field
# (`a0_per_field = 1`), so the run value E0 = 3 is $a_0$, which the driver prints with the intensity it stands for,
# $1.9\times10^{19}$ W/cm².

# %%
from ultrafastq.drivers import BSVDriver

viz.setup(BSVDriver(1), rom, run={"E0": 3.0, "omega": omega})

# %%
fig, ax = plt.subplots()
for a0, c in ((2.0, "C0"), (4.0, "C1"), (8.0, "C3")):
    n, S = spectra[a0]
    ax.loglog(n, S, color=c, label=f"ROM, $a_0$ = {a0:g}")
n_c, S_c = cse.spectrum(4.0, omega)
ax.loglog(n_c, S_c, "C1--", lw=1, label="CSE, $a_0$ = 4")
ax.set(ylim=(1e-12, 2), xlabel="harmonic order n", ylabel="intensity (normalized)", title="relativistic plasma mirror")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 2. Coherent wake emission and the choice of mechanism
#
# Below $a_0 \approx 1$ the surface is not relativistic, and the harmonics come from plasma oscillations excited in the
# density gradient by the Brunel electrons. Their highest frequency is the plasma frequency of the densest layer, so
# the cutoff $\sqrt{n_{\max}/n_c}$ (`cwe_cutoff_order`) does not depend on the intensity. With `mechanism="auto"`
# the mirror switches from CWE to ROM at $a_0 = 1$. In the ROM regime, Edwards and Mikhailova (Sci. Rep. 10, 5154
# (2020)) found an exponent that depends on the similarity parameter, $p \approx 2\ln(N/a_0) + C$ with $N$ the density
# in critical units, floored at the synchrotron value 4/3 (`rom_spectrum_exponent`, used with
# `variable_exponent=True`).

# %%
from ultrafastq.media import cwe_cutoff_order, rom_spectrum_exponent

cwe = PlasmaMirror(density_ratio=225.0, mechanism="cwe")
cwe_cuts = {a0: cwe.cutoff_order(a0) for a0 in (0.3, 0.6, 0.9)}
print(f"CWE cutoff for n_max = 225 n_c: {cwe_cuts} (sqrt(225) = {cwe_cutoff_order(225.0):g})")
auto = PlasmaMirror(density_ratio=100.0, mechanism="auto")
print(f"auto mirror, n_max = 100 n_c: cutoff {auto.cutoff_order(0.5):.1f} at a0 = 0.5 (CWE), "
      f"{auto.cutoff_order(5.0):.1f} at a0 = 5 (ROM)")
exponents = {a0: rom_spectrum_exponent(a0, 400.0) for a0 in (5.0, 10.0, 30.0, 100.0, 400.0)}
print("Edwards-Mikhailova exponent at N = 400:", {a0: round(p, 3) for a0, p in exponents.items()})

# %% [markdown]
# ## 3. A quantum driver on a plasma mirror
#
# `experiment.run_experiment(driver, medium, mean_E0, omega, n_samples)` averages any medium's single-shot spectrum over
# the shots of a driver. For bright squeezed vacuum the shot intensities follow the single-mode law of the driver, so
# the mean $a_0$ of 3 hides shots of $a_0 \approx 8$ and more. Through the $a_0^3$ cutoff those shots extend the
# ensemble spectrum far beyond the coherent one: a plasma mirror is the most statistics-sensitive medium of the library.
# The result also says how the average is to be read (`validity`: the Husimi average of a bright state, exact up to
# corrections of order $1/\bar n$).

# %%
from ultrafastq.drivers import BSVDriver, CoherentDriver
from ultrafastq.experiment import run_experiment

out_coh = run_experiment(CoherentDriver(), rom, mean_E0=3.0, omega=omega)
out_bsv = run_experiment(BSVDriver(1), rom, mean_E0=3.0, omega=omega, n_samples=12)
for name, o in (("coherent", out_coh), ("single-mode BSV", out_bsv)):
    print(f"{name:16s}: -25 dB end H{o['cutoff']:.0f}, plateau knee H{o['cutoff_knee']:.0f}")
print("validity of the average:", out_bsv["validity"])

# %% [markdown]
# The shot law behind the ensemble, as the `intensity_law` view draws single-mode BSV on a logarithmic axis to
# $8\langle I\rangle$, with the intensity of $a_0 = 8$ marked: $(8/3)^2 = 7.1$ times the mean, which 0.77 % of the
# shots exceed. The badge reads "caution": the law is the bright-limit gamma law.

# %%
viz.mechanism(BSVDriver(1), "intensity_law", threshold=(8 / 3) ** 2, x_max=8.0, log=True, y_min=1e-4)

# %% [markdown]
# The two runs as `viz.draw` draws the BSV result, with the coherent reference at the same mean that
# `run_experiment` returns beside it: the run's setup as the strip, the ensemble spectrum against the coherent one
# on one scale, and the 12 nodes of the shot law. The strong shots carry the BSV spectrum far beyond the coherent
# cutoff: its −25 dB end lies at H731.6, the coherent one at H125.0. The badge reads "bright limit", the Husimi
# average of the result's validity; the note under the figure adds that the ensemble's knee and end rest on its
# strongest node, which 12 samples leave unconverged (the check below needs only their order).

# %%
viz.draw(out_bsv)

# %% [markdown]
# ## 4. Entangled pairs from relativistic four-wave mixing
#
# In an underdense plasma (plasma frequency $\omega_p < \omega$) the relativistic mass increase of the electrons is a
# third-order nonlinearity. Two pumps of normalized amplitudes $\alpha_{1,2} < 1$ then create signal-idler pairs at
# $\omega_3 = \omega_4 = \omega_1 - 2\omega_p$ (Qu and Fisch, PRE 110, 065211 (2024)). `PlasmaFWM` gives the growth
# rate ($\Gamma\alpha_1\alpha_2$ with $\Gamma = 3\omega_p^2/2\omega_3$ for identical polarizations; two thirds of it for
# the orthogonal pumps of the entangled-pair geometry), the two-mode squeeze parameter accumulated over a plasma of
# $L/\lambda_1$ pump wavelengths, the mean pair number $\sinh^2 r$ per mode, the emission angle and the rate of the
# competing stimulated Raman instability. Frequencies in units of $\omega_1$.

# %%
from ultrafastq.media import PlasmaFWM

fwm = PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.1)
L_single = 0.15 / fwm.orthogonal_growth_rate()           # the plasma length that gives r = 0.15
print(f"growth rate: identical polarizations {fwm.growth_rate():.3e} omega_1, orthogonal {fwm.orthogonal_growth_rate():.3e} omega_1")
print(f"r = 0.15 needs {L_single:.0f} pump wavelengths (about {L_single * 1e-3:.1f} mm at 1 um); "
      f"pairs per mode sinh^2 r = {fwm.pair_number(L_single):.4f}")
print(f"pair emission half-angle {np.degrees(fwm.emission_angle()):.2f} deg; Raman noise rate / FWM rate = "
      f"{fwm.srs_rate() / fwm.growth_rate():.1f}")
psi_pol = fwm.polarization_state()
rho_pt = np.outer(psi_pol, psi_pol).reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)   # transpose of photon 4
en_numeric = float(np.log2(np.abs(np.linalg.eigvalsh(rho_pt)).sum()))
print(f"pair polarization state (HH, HV, VH, VV) = {np.round(psi_pol, 5)}; logarithmic negativity "
      f"{fwm.log_negativity():.7f} ebit (partial transpose of the state: {en_numeric:.7f})")
lengths = np.linspace(0, 20000, 201)
r_of_L = np.array([fwm.squeeze_parameter(L) for L in lengths])

# %% [markdown]
# The four-wave mixing medium as its card: the two pump amplitudes and the plasma frequency (units of $\omega_1$),
# with the emission half-angle (0.0328 rad), the growth rate for identical polarizations and the pairs' logarithmic
# negativity computed.

# %%
viz.draw(fwm)

# %% [markdown]
# Orthogonally polarized pumps make polarization-entangled pairs. Collected at the emission angle $\theta$ (and the
# polar angle $\pi/4$), the pair is in the state $[\cos\Delta(|HV\rangle + |VH\rangle) + \sin\Delta(|HH\rangle +
# |VV\rangle)]/\sqrt2$ with $\Delta = \varphi_{30} - \varphi_{40}$, $\tan\varphi_{30} = \cos\theta$,
# $\tan(\varphi_{40} + \pi/2) = 1/\cos\theta$ (Qu and Fisch, Eqs. 23-24). Its Schmidt coefficients are
# $|\cos\Delta \pm \sin\Delta|/\sqrt2$, so its logarithmic negativity is $\log_2(1 + |\cos 2\Delta|)$, which the
# partial transpose above confirms. At the small emission angle of these pumps $\Delta$ is close to $\pi/2$: the pair
# is nearly the Bell state $(|HH\rangle + |VV\rangle)/\sqrt2$, one ebit. (The paper's closed form, $\log[2\cos\Delta]$,
# is not the negativity of this state and is negative here; the library evaluates the state itself since release
# 2.29.0.)
#
# A single pair over a millimetre, and a competing Raman instability ten times faster: this is why the same authors
# turned to the Raman process itself. The model enforces its domain: relativistic pumps ($\alpha \geq 1$) or an
# overdense plasma are refused, and so is the pair geometry when the second pump, at $\omega_2 = \omega_1 -
# 4\omega_p$, cannot propagate ($\omega_p \geq 0.2\,\omega_1$).

# %%
try:
    PlasmaFWM(alpha1=1.2, alpha2=0.1)
    refused = None
except ValueError as exc:
    refused = str(exc)
print("PlasmaFWM(alpha1=1.2):", refused)
try:
    PlasmaFWM(alpha1=0.1, alpha2=0.1, omega_p_ratio=0.3).log_negativity()
    refused_geometry = None
except ValueError as exc:
    refused_geometry = str(exc)
print("PlasmaFWM(omega_p_ratio=0.3).log_negativity():", refused_geometry)

# %% [markdown]
# ## 5. Squeezing mediated by plasma waves (preprint)
#
# Qu and Fisch (arXiv:2507.12288, a preprint in the library's provenance registry) let two pumps detuned by $2\omega_p$
# drive Stokes and anti-Stokes sidebands through the plasma wave. Their Bogoliubov combination is squeezed with
# $r = \operatorname{artanh}(\alpha_1/\alpha_2)$, set by the pump ratio, and the thermal plasma waves
# ($\bar n_{\rm th} = k_BT/\hbar\omega_p$) do not destroy the squeezing but bound it: the quadrature variance tends to
# $(\bar n_{\rm th} + \tfrac12)e^{-2r}$ (vacuum $\tfrac12$), squeezed below vacuum when
# $2\bar n_{\rm th} + 1 < e^{2r}$. The price is the growth rate $G = \sqrt{\alpha_2^2 - \alpha_1^2}\,g$, which vanishes as
# $\alpha_1 \to \alpha_2$. `PlasmaSRSqueezer` returns these closed forms.

# %%
from ultrafastq.media import PlasmaSRSqueezer

srs = PlasmaSRSqueezer(alpha1=0.1 * np.tanh(4.0), alpha2=0.1, temperature_ev=1.0, hbar_omega_p_ev=0.1)
print(f"r = {srs.bogoliubov_r:.3f}, thermal phonons {srs.thermal_phonons:.0f}, squeezing {srs.squeezing_db():.1f} dB, "
      f"squeezed below vacuum: {srs.squeezing_condition()}, photons per mode {srs.mode_photon_number():.0f}, "
      f"growth rate {srs.effective_growth_rate():.2e} omega_3")

# %% [markdown]
# The squeezer as its card: the pump amplitudes set for $r = 4$, the plasma's temperature and wave energy, and the
# squeezing it computes, −21.5 dB with ten thermal phonons.

# %%
viz.draw(srs)

# %%
rs = np.linspace(0.05, 5.0, 100)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
ax1.semilogy(lengths[1:] / 1000, np.sinh(r_of_L[1:]) ** 2, color="C0")
ax1.plot([L_single / 1000], [fwm.pair_number(L_single)], "o", color="C3", label="r = 0.15")
ax1.set(xlabel="plasma length (1000 pump wavelengths)", ylabel="pairs per mode, sinh$^2 r$", title="relativistic FWM")
ax1.legend(fontsize=8)
db_curves = {}
for nth, c in ((0.0, "k"), (1.0, "C0"), (10.0, "C1"), (100.0, "C3")):
    db = [PlasmaSRSqueezer(alpha1=0.1 * np.tanh(r), alpha2=0.1, temperature_ev=nth * 0.1, hbar_omega_p_ev=0.1).squeezing_db()
          for r in rs]
    db_curves[nth] = np.array(db)
    ax2.plot(rs, db, color=c, label=f"$\\bar n_{{th}}$ = {nth:g}")
ax2.axhline(0.0, color="k", lw=0.8)
ax2.set(xlabel="r = artanh($\\alpha_1/\\alpha_2$)", ylabel="quadrature variance / vacuum (dB)",
        title="Raman squeezing with thermal plasma waves")
ax2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# The nonlinear Compton scattering of electrons in a squeezed vacuum and the two-photon synchrotron emission that the
# same module provides belong to free electrons: [Chapter 8](../08_free_electron_and_xray_optics/README.md).
#
# ## Checks
#
# The ROM spectrum falls as $n^{-8/3}$ and its cutoff scales as $\gamma^3$; the CWE cutoff is $\sqrt{225} = 15$ at
# every $a_0 < 1$ and the automatic mirror switches mechanism at $a_0 = 1$; the variable exponent falls with $a_0$ to
# the floor 4/3; BSV extends the plasma-mirror harmonics; the FWM rates reproduce the worked example of Qu and Fisch
# ($1.875\times10^{-4}$ and $1.25\times10^{-4}\,\omega_1$, $r = 0.15$ over about 1200 wavelengths) and the Raman noise
# outruns them about ten times; the pair's logarithmic negativity is that of the partial transpose of its state, close
# to one ebit, and the geometry is refused where the second pump cannot propagate; the SRS squeezer follows its closed
# forms, with the thermal floor and the vanishing growth rate.

# %%
assert all(abs(s + 8 / 3) < 0.01 for s in slopes.values())
assert np.isclose(rom_cutoff_order(8.0) / rom_cutoff_order(4.0), (gamma_max_surface(8.0) / gamma_max_surface(4.0)) ** 3)
assert all(np.isclose(c, 15.0) for c in cwe_cuts.values())
assert np.isclose(auto.cutoff_order(0.5), 10.0) and auto.cutoff_order(5.0) > 100.0
ex = list(exponents.values())
assert all(a >= b for a, b in zip(ex, ex[1:])) and min(ex) >= 4 / 3 and np.isclose(ex[-1], 4 / 3)
assert out_bsv["cutoff"] > 1.2 * out_coh["cutoff"] and out_bsv["cutoff_knee"] > out_coh["cutoff_knee"]
assert np.isclose(fwm.growth_rate(), 1.875e-4) and np.isclose(fwm.orthogonal_growth_rate(), 1.25e-4)
assert 800 < L_single < 2000 and np.isclose(fwm.pair_number(L_single), np.sinh(0.15) ** 2)
assert 5 < fwm.srs_rate() / fwm.growth_rate() < 20 and refused is not None and refused_geometry is not None
assert abs(fwm.log_negativity() - en_numeric) < 1e-12 and 0.999 < fwm.log_negativity() <= 1.0
assert np.isclose(srs.bogoliubov_r, 4.0) and np.isclose(srs.asymptotic_quadrature_variance(), 10.5 * np.exp(-8.0))
assert srs.squeezing_condition() and srs.squeezing_db() < -20
nth_ok = [(2 * nth + 1 < np.exp(2 * rs)) == (db_curves[nth] < 0) for nth in db_curves]
assert all(np.all(x) for x in nth_ok)
s_close = PlasmaSRSqueezer(alpha1=0.0999999, alpha2=0.1)
assert np.isclose(s_close.effective_growth_rate(), np.sqrt(0.1**2 - 0.0999999**2) * s_close.coupling_g())
assert s_close.effective_growth_rate() < 1e-2 * PlasmaSRSqueezer(alpha1=0.05, alpha2=0.1).effective_growth_rate()
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `PlasmaMirror` gives ROM, CSE and CWE spectra with their cutoff laws ($\gamma^3$ for ROM, $\sqrt{n_{\max}/n_c}$ for
#   CWE) and composes with any driver through `run_experiment`.
# - `PlasmaFWM` and `PlasmaSRSqueezer` give the pair rates, the pairs' polarization entanglement and the squeezing of
#   plasma as a quantum-optical medium; the Raman squeezer rests on a preprint.
# - These are closed-form models: use them for scalings and estimates, not as a substitute for particle-in-cell
#   simulations.
# - Next: electron-light entanglement (6.11) and the showcase of this chapter, the electron clamp under bright
#   squeezed vacuum (6.12).
