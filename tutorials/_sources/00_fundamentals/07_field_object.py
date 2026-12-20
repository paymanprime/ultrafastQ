# %% [markdown]
# Drivers (notebook 0.8) describe a quantum state of light; engines need a *field in time*. The field object
# `fields.FieldObject` is the one container between them: on a uniform time grid $t_j$ (atomic units) it holds a
# classical carrier $E_c(t)$, the Gaussian fluctuations of $K$ modes, and optionally a non-Gaussian part,
#
# $$E(t) = E_c(t) + \sum_j g_j(t)\,(\xi_j - \langle\xi_j\rangle), \qquad
#   \xi = (x_1 \dots x_K,\ y_1 \dots y_K),\ \ \alpha_k = x_k + i y_k .$$
#
# A driver fills it in the *mode form*: each mode $k$ has a temporal envelope $u_k(t)$ on the carrier
# $\theta = \omega t + \varphi_{\rm CEP}$, with $E(t) = \sum_k \epsilon_k u_k(t)\,[a_k e^{-i\theta} + a_k^\dagger e^{i\theta}]$
# and the field per unit amplitude $\epsilon = E_0/(2\sqrt{\bar n})$, so that the normally ordered mean of the squared
# peak field is $E_0^2$. Propagators read it and act on the carrier and, through their tangent map, on the patterns
# $g_j$, so the fluctuations follow the field.
#
# **You will learn**
# - how to build the field of a driver, and what its carrier, patterns and state are;
# - the variance of the fluctuations in normal ($P$), symmetric ($W$) and anti-normal ($Q$) order, and sampled shots;
# - the frequency grid, SI units and the round trips to the library's state types;
# - propagation through a linear map (dispersion), and a non-Gaussian part.
#
# Library modules used: `ultrafastq.fields`, `ultrafastq.drivers`, `ultrafastq.phasespace`, `ultrafastq.utils`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import fields
from ultrafastq import phasespace as ps
from ultrafastq.drivers import AmplitudeSqueezedDriver, BSVDriver, CoherentDriver
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. The field of a driver
#
# `fields.from_driver(driver, mean_E0, omega, n_t=..., n_cycles=..., nbar=...)` puts the driver in phase space with
# $\bar n$ photons per pulse and samples its envelopes on $n_t$ points of the sin$^2$ pulse. A coherent drive at
# $10^{14}$ W/cm$^2$ and 800 nm has a carrier equal to the classical field $E_0\sin^2(\pi t/T)\cos\omega t$ and only
# vacuum fluctuations. (Real pulses carry $\sim10^{12}$ photons; $\bar n = 10^4$ keeps the numbers readable.)

# %%
omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1e14)
nbar = 1e4
coh = fields.from_driver(CoherentDriver(), E0, omega, n_t=1024, n_cycles=8, nbar=nbar)
t = coh.t
classical = E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)
print(f"grid: n_t = {coh.n_t}, dt = {coh.dt:.4f} a.u., window {t[-1]:.1f} a.u.; modes K = {coh.n_modes}, "
      f"mode form {coh.mode_form}")
print(f"field per unit amplitude eps = {coh.eps[0]:.4e} a.u.; E0 / (2 sqrt(nbar)) = {E0 / (2 * np.sqrt(nbar)):.4e} a.u.")
print(f"carrier minus the classical field: {np.abs(coh.carrier - classical).max():.1e} a.u. (E0 = {E0:.4f} a.u.)")
print(f"state of the amplitudes: {coh.state.label}, mu = {coh.state.mu[0]:.1f} = sqrt(nbar)")

# %% [markdown]
# The field object of this section as a card: the coherent drive at 800 nm on 1024 time points, one mode whose
# pattern is its envelope on the carrier, and the carrier $E_0\sin^2(\pi t/T)\cos\omega t$ with that envelope
# (dashed, scaled to the carrier).

# %%
viz.draw(coh)

# %% [markdown]
# ## 2. Fluctuations in three orderings, and sampled shots
#
# `variance(R)` is the equal-time variance of the fluctuations in representation $R$: $P$ gives the normally
# ordered (photon-counting) variance, $W$ and $Q$ add the vacuum share $\epsilon^2u(t)^2$ and $2\epsilon^2u(t)^2$. A
# coherent drive has none in $P$. Bright squeezed vacuum has no carrier at all ($\langle E\rangle = 0$): every shot is
# a fluctuation, and its normally ordered variance $\langle{:}E^2{:}\rangle$ reaches $E_0^2$ at the peak, the mean
# intensity of the coherent drive.

# %%
bsv1 = fields.from_driver(BSVDriver(n_modes=1), E0, omega, n_t=1024, n_cycles=8, nbar=nbar)
bsv3 = fields.from_driver(BSVDriver(n_modes=3), E0, omega, n_t=1024, n_cycles=8, nbar=nbar)
print(f"{'field':22s} {'max |carrier|/E0':>17s} {'max Var_P/E0^2':>15s} {'max (Var_W - Var_P)/eps^2':>26s}")
for name, f in (("coherent", coh), ("BSV, one mode", bsv1), ("BSV, three modes", bsv3)):
    vP, vW = f.variance("P"), f.variance("W")
    print(f"{name:22s} {np.abs(f.carrier).max() / E0:17.4f} {vP.max() / E0**2:15.4f} "
          f"{(vW - vP).max() / f.eps[0] ** 2:26.4f}")

# %% [markdown]
# `sample(n, R, rng)` draws $n$ field realizations from the representation's density. One-mode BSV shots all have
# the shape of the pulse, with a random amplitude and sign (only one quadrature is anti-squeezed). With three
# temporal modes the shots change shape from one to the next: sub-pulse structure that a single intensity value per
# shot cannot describe (the trajectory level of chapter 2). The dashed line is the symmetric-order standard deviation;
# the normally ordered variance itself dips *below zero* at the zeros of the carrier, where the field samples the
# squeezed quadrature (sub-vacuum noise), so its square root is not drawn.

# %%
rng = np.random.default_rng(2024)
fig, axes = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True)
tc = t / (2 * np.pi / omega)                         # time in optical cycles
axes[0].plot(tc, coh.carrier / E0, lw=0.8, label="carrier")
axes[0].plot(tc, np.sqrt(coh.variance("W")) / E0 * 50, lw=1.2, label=r"$50\times$ vacuum noise $\sqrt{\mathrm{Var}_W}$")
for ax, f, title in ((axes[1], bsv1, "BSV, one mode"), (axes[2], bsv3, "BSV, three modes")):
    for shot in f.sample(4, "W", rng=rng):
        ax.plot(tc, shot / E0, lw=0.7)
    ax.plot(tc, np.sqrt(f.variance("W")) / E0, "k--", lw=1, label=r"$\sqrt{\mathrm{Var}_W}$")
    ax.set(ylabel="$E/E_0$", title=title)
    ax.legend(fontsize=7, loc="upper right")
axes[0].set(ylabel="$E/E_0$", title="coherent drive")
axes[0].legend(fontsize=7, loc="upper right")
axes[2].set_xlabel("time (optical cycles)")
fig.tight_layout()

# %% [markdown]
# The full two-time covariance $C_R(t, t') = g(t)^{\mathsf T}V_R\,g(t')$ is `covariance(R)`. For three temporal modes it
# has rank six, two quadratures per mode. In normal order it is not positive semidefinite: the squeezed quadratures
# have negative normally ordered variance, the signature of squeezing; in symmetric order it is.

# %%
C3 = bsv3.covariance("P")
rank = np.sum(np.linalg.svd(C3, compute_uv=False) > 1e-10 * np.abs(C3).max())
eig_P = np.linalg.eigvalsh(C3)
eig_W = np.linalg.eigvalsh(bsv3.covariance("W"))
print(f"two-time covariance: shape {C3.shape}, numerical rank {rank}, symmetric {np.allclose(C3, C3.T)}")
print(f"smallest eigenvalue: normal order {eig_P.min():+.3e} a.u.^2, symmetric order {eig_W.min():+.1e} (zero to round-off)")
vP1 = bsv1.variance("P")
print(f"one-mode BSV: min Var_P = {vP1.min():+.3e}, never below -eps^2 = {-bsv1.eps[0] ** 2:+.3e} (the vacuum share)")

# %% [markdown]
# The three-mode field in the view of a field object: its zero mean, the $\pm1\sigma$ band of the symmetric-order
# variance, four sampled shots, and the two-time covariance $C_W(t, t')$ as an image (every 6th point).

# %%
viz.mechanism(bsv3, "field_object", n_shots=4, seed=2024)

# %% [markdown]
# ## 3. Frequency grid and units
#
# `spectrum()` returns $E(\omega) = \int E(t)e^{i\omega t}dt$ on the angular frequencies of the grid
# (`frequencies`, FFT order), `field_from_spectrum` inverts it, and `to_si()` / `FieldObject.from_si` convert the
# grid, the carrier and the patterns to seconds and V/m and back.

# %%
w, S = coh.spectrum()
peak = w[np.argmax(np.abs(S) * (w > 0))]
print(f"spectral peak at {peak / omega:.3f} omega; inverse transform error "
      f"{np.abs(coh.field_from_spectrum(S) - coh.carrier).max():.1e} a.u.")
si = coh.to_si()
print(f"SI: window {si['t'][-1] * 1e15:.2f} fs, peak carrier {np.abs(si['carrier']).max():.4e} V/m, "
      f"omega {si['omega']:.4e} rad/s")
back = fields.FieldObject.from_si(si)
print("round trip through SI:", np.allclose(back.carrier, coh.carrier, rtol=1e-12, atol=0),
      np.allclose(back.patterns, coh.patterns, rtol=1e-12, atol=0))

# %% [markdown]
# ## 4. Round trips to the library's state types
#
# The field object is a view of states the rest of the library already knows: `phase_space()` gives the driver's
# `phasespace.GaussianState` with its field map, `to_multimode_gaussian()` the quadrature-convention
# `MultimodeGaussianState` of notebook 0.3, and `from_mode_state` builds a field back from it. `mode_spec()` lists the
# temporal modes as `Mode` objects on the `time` carrier (notebook 0.4).

# %%
st = bsv3.phase_space()
mg = bsv3.to_multimode_gaussian()
rebuilt = fields.from_mode_state(bsv3.t, mg, bsv3.envelopes, bsv3.eps, bsv3.omega)
print(f"phase_space(): {type(st).__name__} with {st.n_modes} modes, nbar per mode {np.round(st.nbar, 1)}, "
      f"field map: {st.field_map is not None}")
print(f"to_multimode_gaussian(): covariance {mg.cov.shape}, physical {mg.is_physical()}")
print("from_mode_state round trip: patterns equal", np.allclose(rebuilt.patterns, bsv3.patterns),
      "| N equal", np.allclose(rebuilt.state.N, bsv3.state.N), "| M equal", np.allclose(rebuilt.state.Mm, bsv3.state.Mm))
for m in bsv3.mode_spec():
    print(f"  mode {m.label}: carrier {m.carrier}, centroid {m.center:.1f} a.u., rms width {m.width:.1f} a.u.")

# %% [markdown]
# ## 5. Propagation through a linear map
#
# `propagate(fmap, linear=True)` sends the carrier and every pattern through a map of real fields on the grid; for a
# linear map this is exact, and the state of the amplitudes is untouched. Here an amplitude-squeezed pulse (built with
# `from_mode_state` on a window three times the pulse, so that it can spread) passes a group-delay dispersion
# $\varphi_2 = 4\times10^4$ a.u.$^2$ ($\approx 24$ fs$^2$), applied in the frequency domain as
# $E(\omega) \to E(\omega)e^{i\varphi_2(\omega-\omega_0)^2/2}$. The variance of the fluctuations stretches exactly as the
# carrier does, and both energies are conserved (an all-pass map). For nonlinear maps the patterns follow the tangent
# map; `propagate_uppe` uses the pulse propagation equation of chapter 5.

# %%
T_pulse = 8 * 2 * np.pi / omega
tg = np.linspace(0.0, 4 * T_pulse, 4096)
env = np.where((tg > 1.5 * T_pulse) & (tg < 2.5 * T_pulse), np.sin(np.pi * (tg - 1.5 * T_pulse) / T_pulse) ** 2, 0.0)
r_sq = 0.5
amp_sq = ps.displaced_squeezed(np.sqrt(nbar - np.sinh(r_sq) ** 2), r_sq, 0.0)     # squeezed along its mean
pulse = fields.from_mode_state(tg, amp_sq, env[None, :], [E0 / (2 * np.sqrt(nbar))], omega, label="amplitude squeezed")
phi2 = 4e4


def gdd(e):
    spec = np.fft.rfft(e)
    w_pos = 2 * np.pi * np.fft.rfftfreq(e.size, pulse.dt)
    return np.fft.irfft(spec * np.exp(0.5j * phi2 * (w_pos - omega) ** 2), n=e.size)


chirped = pulse.propagate(gdd, linear=True, label="after GDD")


def rms_width(y):
    p = y / y.sum()
    c = np.sum(p * tg)
    return np.sqrt(np.sum(p * (tg - c) ** 2))


widths = {name: (rms_width(f.carrier**2), rms_width(f.variance("W"))) for name, f in (("before", pulse), ("after", chirped))}
energy = {name: (np.sum(f.carrier**2) * f.dt, np.sum(f.variance("W")) * f.dt) for name, f in (("before", pulse), ("after", chirped))}
for name in ("before", "after"):
    print(f"{name:6s}: rms width of E_c^2 {widths[name][0]:6.1f} a.u., of Var_W {widths[name][1]:6.1f} a.u.; "
          f"carrier energy {energy[name][0]:.6f}, fluctuation energy {energy[name][1]:.6e} (a.u.)")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
for f, lab in ((pulse, "before"), (chirped, "after GDD")):
    a1.plot(tg / T_pulse, f.carrier / E0, lw=0.5, label=lab)
    a2.plot(tg / T_pulse, f.variance("W") / pulse.variance("W").max(), label=lab)
a1.set(xlim=(1.2, 2.8), xlabel="time (pulse lengths)", ylabel="carrier $E_c/E_0$")
a2.set(xlim=(1.2, 2.8), xlabel="time (pulse lengths)", ylabel=r"$\mathrm{Var}_W$ (normalized)")
a1.legend(fontsize=8)
a2.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 6. A non-Gaussian part
#
# Some fields are not Gaussian: a heralded photon, a cat, the samples of a nonlinear engine. `NonGaussianPart` holds
# either weighted samples of the mode amplitudes in a stated representation, or the Fock density matrix of a few
# principal modes; the field's `state` then holds the moment-matched Gaussian. A single photon $|1\rangle$ has
# $N = 1$, $M = 0$: its moment-matched Gaussian is thermal light with $\bar n = 1$.

# %%
rho1 = np.zeros((3, 3), complex)
rho1[1, 1] = 1.0                                     # |1><1| with n_max = 2
photon = fields.NonGaussianPart("fock", modes=(0,), rho=rho1, n_max=2, note="a heralded single photon")
mom = photon.moments()
print(f"Fock part: mu = {mom['mu'][0].real:.1f}, N = {mom['N'][0, 0].real:.1f}, M = {abs(mom['M'][0, 0]):.1f}")
single = fields.from_mode_state(tg, ps.thermal(mom["N"][0, 0].real), env[None, :], [E0 / (2 * np.sqrt(nbar))], omega,
                                nongaussian=photon, label="single photon")
eps1 = single.eps[0]
print(f"field with the Fock part: non-Gaussian kind {single.nongaussian.kind!r}; peak Var_P / eps^2 = "
      f"{single.variance('P').max() / eps1**2:.4f} (2 <a^dag a> = 2)")
samples = fields.NonGaussianPart("samples", amplitudes=ps.thermal(1.0).sample("W", 50_000, rng=np.random.default_rng(3)),
                                 representation="W")
print(f"Wigner samples of thermal light: N from the samples {samples.moments()['N'][0, 0].real:.3f} "
      f"(the vacuum share 1/2 removed; exact 1)")

# %% [markdown]
# The Fock part of the heralded photon as a Wigner function: negative around the origin, where $\pi W(0, 0) = -1$,
# which no Gaussian state reaches, its moment-matched thermal light included.

# %%
viz.mechanism(photon, "phase_space")

# %% [markdown]
# ## Checks
#
# The coherent carrier against the classical field, $\epsilon = E_0/2\sqrt{\bar n}$, the vacuum shares of $W$ and $Q$,
# $\langle{:}E^2{:}\rangle$ of BSV at $E_0^2$, the rank of the three-mode covariance, the spectral peak at $\omega$ and the
# round trips (FFT, SI, state types), the dispersion's conservation laws, and the Fock part's moments.

# %%
assert np.abs(coh.carrier - classical).max() < 1e-12 and abs(coh.eps[0] - E0 / (2 * np.sqrt(nbar))) < 1e-15
assert np.abs(coh.variance("P")).max() < 1e-20
for f in (coh, bsv3):
    uu = np.sum((f.envelopes * f.eps[:, None]) ** 2, axis=0)
    assert np.abs(f.variance("W") - f.variance("P") - uu).max() < 1e-15
    assert np.abs(f.variance("Q") - f.variance("P") - 2 * uu).max() < 1e-15
assert np.abs(bsv1.carrier).max() == 0 and abs(bsv1.variance("P").max() / E0**2 - 1) < 2e-3
assert rank == 6 and eig_P.min() < 0 and eig_W.min() > -1e-12 * np.abs(eig_W).max() and abs(peak / omega - 1) < 0.05
assert -bsv1.eps[0] ** 2 < vP1.min() < 0
assert np.abs(coh.field_from_spectrum(S) - coh.carrier).max() < 1e-12
assert np.allclose(back.carrier, coh.carrier, rtol=1e-12, atol=0)
assert np.allclose(rebuilt.patterns, bsv3.patterns) and np.allclose(rebuilt.state.Mm, bsv3.state.Mm)
assert abs(energy["after"][0] / energy["before"][0] - 1) < 1e-10 and abs(energy["after"][1] / energy["before"][1] - 1) < 1e-10
assert widths["after"][0] > 1.5 * widths["before"][0] and abs(widths["after"][1] / widths["after"][0] - 1) < 1e-3
assert abs(mom["N"][0, 0] - 1) < 1e-12 and abs(mom["M"][0, 0]) < 1e-12
assert abs(single.variance("P").max() / eps1**2 - 2) < 1e-3
assert abs(samples.moments()["N"][0, 0].real - 1) < 0.05
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - `fields.from_driver` and `from_mode_state` build a `FieldObject`: carrier, patterns, the state of the amplitudes,
#   the time grid; `variance`, `covariance` and `sample` give its fluctuations in $P$, $W$ or $Q$ order.
# - `spectrum`, `to_si`, `phase_space`, `to_multimode_gaussian` and `mode_spec` connect it to frequencies, units and
#   the other state types, with exact round trips.
# - `propagate` follows the fluctuations through any map of the field (exactly for linear ones); a `NonGaussianPart`
#   carries what a Gaussian cannot.
# - Next: the drivers themselves, the media they drive, and an experiment that composes them (notebook 0.8).
#   Propagation through gases is chapter 5 ([Propagation and decoherence](../05_propagation_and_decoherence/README.md)).
