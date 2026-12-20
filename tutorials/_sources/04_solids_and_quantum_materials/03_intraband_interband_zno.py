# %% [markdown]
# Zinc oxide was the first crystal in which high harmonics were seen (Ghimire et al., Nat. Phys. 7, 138 (2011)). Two
# currents radiate in a driven semiconductor. The **intraband** current, $j_\mathrm{intra} = \sum_n \rho_{nn} v_n$, is
# the motion of carriers inside their bands: the field accelerates them through a non-parabolic band, $\dot k = -E$,
# and their velocity $v_n(k)$ becomes anharmonic. The **interband** current is the polarization of electron-hole
# pairs, $j_\mathrm{inter} = \sum_{n \neq m}\rho_{mn}v_{nm}$: pairs created near the minimum gap separate, return and
# recombine, emitting at the gap energy they meet. The second picture predicts emission above the gap, the first at
# all orders (Vampa et al., PRL 113, 073901 (2014)).
#
# The library's ZnO is the two-band model of Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I: cosine
# series for the bands along Γ-M and the k·p dipole $d(k) = \sqrt{E_p / 2\varepsilon_g(k)^2}$, with their dephasing
# time $T_2 = 1$ fs.
#
# **You will learn**
# - what a registry material carries (band model, dephasing, references, cell data) and how its effective mass
#   compares with measurement;
# - that the band-basis SBE reproduces the reference two-band solver of `theory.bloch_quantum_optics`;
# - how to split a spectrum into intraband and interband parts, in two conventions of the interband current;
# - the crystal as a response model (`SolidResponse`): its perturbative limit and the whole emission of strong shots;
# - what this one-line model does not reproduce.
#
# Library modules used: `ultrafastq.solids.materials`, `ultrafastq.solids.sbe_bands`, `ultrafastq.solids.response`,
# `ultrafastq.solids.saturation`, `ultrafastq.theory.bloch_quantum_optics`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")
EV, VPA = 27.211386, 1 / 51.422067          # hartree in eV; V/A in atomic units of field

# %% [markdown]
# The experiment as `viz.setup` draws it: the Gaussian mid-infrared pulse of Rivera-Dean et al. (sections 2-3,
# `MidInfraredPulse`) and ZnO as the response model of sections 4-5 (`SolidResponse`), its harmonics on a
# spectrometer. The crystal is bulk: the library models no film.

# %%
from ultrafastq.measure import Spectrometer
from ultrafastq.solids import SolidResponse, material
from ultrafastq.theory.bloch_quantum_optics import MidInfraredPulse

viz.setup(MidInfraredPulse(), SolidResponse(material("ZnO:Gamma-M"), 45.56335 / 3250.0, n_cycles=8, pts_per_cycle=300,
                                            n_k=128), Spectrometer())

# %% [markdown]
# ## 1. The material
#
# `material(name)` builds a registry entry: a `Material` with a band model (here a `BandModel` from the k·p
# two-band form), the dephasing time, the references and cell data (the cell volume and the electrons per cell enter
# the breakdown criterion of notebook 4.12). The effective mass $m^*$ of the conduction band at its minimum is not
# fitted to anything; the measured electron mass of ZnO is 0.24 $m_e$ (Makino et al., arXiv:cond-mat/0507009,
# Table I, citing Landolt-Börnstein).

# %%
from ultrafastq.solids import material
from ultrafastq.solids.saturation import effective_mass

zno = material("ZnO:Gamma-M")
bm = zno.band_model
g_lo, g_hi = bm.gap_range()
m_star = effective_mass(bm)
print(f"{zno.name}: {bm.n_bands} bands, {zno.n_occupied} occupied; T2 = {zno.T2 * 0.02418884:.2f} fs")
for ref in zno.references:
    print("  reference:", ref)
print(f"gap {g_lo * EV:.3f} eV at Gamma, {g_hi * EV:.2f} eV at the zone edge; lattice constant {bm.meta['lattice']:.3f} bohr")
print(f"effective mass {m_star:.3f} m_e against the measured 0.24 m_e ({100 * (m_star / 0.24 - 1):+.1f} %)")

fig, ax = plt.subplots()
kk = bm.k / (0.5 * bm.period)
for n, name in enumerate(("valence", "conduction")):
    ax.plot(kk, bm.energies[:, n] * EV, label=name)
ax.set(xlabel=r"$k$ (units of the zone edge)", ylabel="energy (eV)", title="ZnO along Gamma-M (Rivera-Dean et al. 2024)")
ax2 = ax.twinx()
ax2.plot(kk, np.abs(bm.dipoles[:, 0, 1]), "k:", label="k.p dipole")
ax2.set_ylabel("dipole (bohr)")
ax2.grid(False)
ax.legend(loc="center left", fontsize=8)
fig.tight_layout()

# %% [markdown]
# The same bands as `band_transitions` draws them, with an electron driven from the gap at Γ by an eight-cycle
# $\sin^2$ pulse of 0.5 V/Å at 3.25 µm (section 5's strong shot): $A_0 = E_0/\omega$ carries it across the whole
# zone, and its transition energy sweeps from the 3.3 eV gap up to the 11.8 eV at the zone edge. The badge reads "?
# validity unknown": the view checks no regime.

# %%
viz.mechanism(zno, "band_transitions", E0=0.5 * VPA, omega=45.56335 / 3250.0, n_cycles=8)

# %% [markdown]
# ## 2. The band-basis SBE reproduces the reference solver
#
# `theory.bloch_quantum_optics.solve_bloch` integrates the two-band equations of Rivera-Dean et al. for a Gaussian pulse
# (`MidInfraredPulse`: 3.25 µm, here 0.5 V/Å and a four-cycle intensity FWHM). `sbe_band_basis` solves the general
# $N$-band problem on the tabulated `BandModel`. With the same vector potential they must agree. The reference
# subtracts the small residual area of its truncated Gaussian (a constant field of $2\times10^{-4}$ of the peak, so
# that $A = 0$ at both ends); integrating $A = -\int E\,dt$ from zero instead keeps it, and the intraband current, a
# function of $k + A$, changes at the per-cent level.

# %%
from ultrafastq.solids import BandModel, sbe_band_basis
from ultrafastq.theory.bloch_quantum_optics import AU_TIME_FS, MidInfraredPulse, solve_bloch, zno_bands

pulse4 = MidInfraredPulse(field_v_per_a=0.5, wavelength_um=3.25, fwhm_cycles=4.0)
ref = solve_bloch(zno_bands("x"), pulse4, t2_fs=1.0, n_k=128, dt=1.0)
kp = BandModel.from_kp_two_band(zno_bands("x"))
same_A = sbe_band_basis(kp, pulse4.field, ref["t"], n_k=128, T2=1.0 / AU_TIME_FS, vector_potential=pulse4.vector_potential)
from_zero = sbe_band_basis(kp, pulse4.field, ref["t"], n_k=128, T2=1.0 / AU_TIME_FS)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


d_intra, d_pol = rel(same_A["j_intra"], ref["M_tra"]), rel(same_A["P"], ref["M_ter"])
d_zero = rel(from_zero["j_intra"], ref["M_tra"])
print(f"{len(ref['t'])} time points; same vector potential: intraband current {d_intra:.1e}, interband polarization "
      f"{d_pol:.1e} (relative L2 differences)")
print(f"vector potential integrated from zero: intraband current {100 * d_zero:.1f} % off")
print(f"j_total = j_intra + j_inter to {np.max(np.abs(same_A['j_total'] - same_A['j_intra'] - same_A['j_inter'])):.0e}")

# %% [markdown]
# ## 3. Intraband and interband harmonics
#
# With the pulse of Rivera-Dean et al. (0.5 V/Å, a nine-cycle intensity FWHM, $T_2 = 1$ fs) the reference solver's
# `harmonic_spectrum` resolves the two parts. The minimum gap (3.3 eV) lies at order 8.7, the maximum (11.8 eV) at
# order 31: below the gap the intraband current dominates, above it the interband polarization, at every odd order
# from H11 to H25 by factors of 5 to 500 (the record `solids` checks a factor above 10 at H11, H15, H19, H21 and
# H25). Note the excited fraction: half of the electrons of this one line end in the conduction band (section 6).

# %%
from ultrafastq.theory.bloch_quantum_optics import harmonic_spectrum as bloch_spectrum

sol = solve_bloch(zno_bands("x"), MidInfraredPulse(), t2_fs=1.0, n_k=128, dt=1.0)
w = MidInfraredPulse().omega
q_gap, q_top = g_lo / w, g_hi / w
eta = np.arange(0.5, 34.0, 0.05)
s_intra, s_inter = bloch_spectrum(sol, eta, part="intra"), bloch_spectrum(sol, eta, part="inter")
odd = np.array([3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25], float)
ratio_ref = bloch_spectrum(sol, odd, part="inter") / bloch_spectrum(sol, odd, part="intra")
print(f"gap orders {q_gap:.1f} to {q_top:.1f}; excited fraction after the pulse {sol['excited_fraction']:.3f}")
print("interband/intraband:", " ".join(f"H{int(q)} {r:.3g}" for q, r in zip(odd, ratio_ref)))

fig, ax = plt.subplots()
ax.semilogy(eta, s_intra, label="intraband")
ax.semilogy(eta, s_inter, label="interband")
ax.axvline(q_gap, color="k", ls=":", lw=1)
ax.axvline(q_top, color="k", ls=":", lw=1)
ax.text(q_gap + 0.3, 1e-14, "minimum gap", fontsize=8)
ax.set(xlabel="harmonic order", ylabel="intensity (a.u.)", ylim=(1e-16, None),
       title="ZnO, 0.5 V/A, 3.25 µm, 9-cycle FWHM, $T_2$ = 1 fs")
ax.legend(fontsize=8)
fig.tight_layout()

# %% [markdown]
# ## 4. The crystal as a response model
#
# `SolidResponse` wraps a material as a response model of the theory core: the same interface atoms have, so crystals go
# through the ensemble machinery of quantum drivers (notebooks 4.7 and 4.12). Its observables are harmonic amplitudes
# and intensities at chosen orders, their intraband and interband parts, the spectrum and the conduction population
# at the end of the pulse ("ionization"). The amplitude of order $q$ is the Fourier transform of the polarization,
# $P(\Omega) = \int j(t)\, e^{-i\Omega t}\, dt / (i\Omega)$ at $\Omega = q\omega$, computed from the current, as the
# radiated field $\propto dj/dt$ requires; no window function is applied, as for atoms. After the pulse the propagation
# continues without field for $\ln(10^6)\,T_2$, so that the coherences the pulse leaves behind radiate their decay
# inside the integral. Fields are callables on the window $[0, n_\mathrm{cycles}\,2\pi/\omega]$; a $\sin^2$ envelope
# over whole cycles has zero area.
#
# At weak field the response is perturbative: the intensity of order $q$ grows as $E_0^{2q}$. Between 0.005 and
# 0.006 V/Å the fitted exponents of $I_1$ and $I_3$ against the intensity $E_0^2$ must be 1 and 3.

# %%
from ultrafastq.solids import SolidResponse

wz = 45.56335 / 3250.0
Tz = 8 * 2 * np.pi / wz


def sin2(field_vpa):
    return lambda t: field_vpa * VPA * np.sin(np.pi * np.asarray(t) / Tz) ** 2 * np.cos(wz * np.asarray(t))


weak = SolidResponse(zno, wz, n_cycles=8, pts_per_cycle=300, orders=[1, 3], n_k=128)
b = weak.response([sin2(0.005), sin2(0.006)], ("harmonic_intensities", "ionization"))
I_weak = b["harmonic_intensities"]
expo = np.log(I_weak[1] / I_weak[0]) / np.log(1.2**2)
print(f"{weak.name}: field-free decay {weak.decay_time:.0f} a.u. ({weak.decay_time * wz / (2 * np.pi):.2f} cycles) after the window")
print(f"intensity exponents H1 {expo[0]:.3f}, H3 {expo[1]:.3f}; conduction population {b['ionization'][0]:.1e} and "
      f"{b['ionization'][1]:.1e}")

# %% [markdown]
# The weak-field batch as `viz.draw` draws it: H1 and H3 of the two shots, sample 1 at 0.005 V/Å (solid) and sample
# 2 at 0.006 V/Å (dotted), with each shot's excited fraction printed (`ionization`); from one shot to the other H3
# grows by $1.2^6 = 3.0$ and H1 by $1.2^2 = 1.44$, the perturbative exponents. The two shots are a scan, not draws
# of one ensemble, so their mean is left out (`mean=False`). The badge reads "? no validity statement": the batch
# states none.

# %%
viz.draw(b, mean=False)

# %% [markdown]
# ## 5. Strong shots and the two conventions of the interband current
#
# Is the interband dominance above the gap a property of the long Gaussian pulse? Drive the same band model with an
# eight-cycle $\sin^2$ pulse at 0.5 and at 0.3 V/Å through `SolidResponse`.
#
# **The static polarization.** After such a shot the carriers left in the conduction band are displaced: the intraband
# current has ended, but its polarization $P_\mathrm{intra} = \int j_\mathrm{intra}\,dt$ has not returned to zero. A
# static polarization radiates nothing, and the amplitudes computed from the current do not see it. To show both,
# `sbe_band_basis` is run on the same grid with the field switched off after the pulse, which is what `SolidResponse`
# does inside.
#
# **Two conventions.** The interband current has two common definitions: the velocity form
# $\sum_{n\neq m}\rho_{mn}v_{nm}$ (`j_inter`, the one `SolidResponse` uses) and the time derivative of the interband
# polarization, $dP/dt$ (`j_inter_dP`, the convention of the reference solver). They differ by field-driven terms.

# %%
odd_s = np.arange(1, 26, 2)
strong = SolidResponse(zno, wz, n_cycles=8, pts_per_cycle=300, orders=list(odd_s), n_k=128)
bs = strong.response([sin2(0.5), sin2(0.3)], ("intraband_intensities", "interband_intensities"))
ratio_05, ratio_03 = bs["interband_intensities"] / bs["intraband_intensities"]
print(f"largest current left at the end of the decay: {bs.meta['end_current_fraction']:.0e} of its peak")
print("0.5 V/A:", " ".join(f"H{q} {r:.3g}" for q, r in zip(odd_s, ratio_05)))
print("0.3 V/A:", " ".join(f"H{q} {r:.3g}" for q, r in zip(odd_s, ratio_03)))

dt8 = strong.t_grid[1] - strong.t_grid[0]
n_win = strong.t_grid.size
t_ext = dt8 * np.arange(n_win + int(np.ceil(strong.decay_time / dt8)))
bb = sbe_band_basis(bm, lambda t: np.where(np.asarray(t) <= Tz, sin2(0.5)(np.minimum(t, Tz)), 0.0), t_ext, n_k=128, T2=zno.T2)
om_s = odd_s * wz


def emission(j):                                # |P(q omega)|^2 from the current, as SolidResponse computes it
    return np.abs(np.trapezoid(j[None, :] * np.exp(-1j * np.outer(om_s, t_ext)), t_ext, axis=1) / om_s) ** 2


Y_intra = emission(bb["j_intra"])
ratio_vel, ratio_dP = emission(bb["j_inter"]) / Y_intra, emission(bb["j_inter_dP"]) / Y_intra
P_intra = np.concatenate([[0.0], np.cumsum(0.5 * (bb["j_intra"][1:n_win] + bb["j_intra"][:n_win - 1]) * dt8)])
static = P_intra[-1] / np.max(np.abs(P_intra))
end_j = bb["j_intra"][n_win - 1] / np.max(np.abs(bb["j_intra"]))
dev_sr = np.max(np.abs(ratio_vel / ratio_05 - 1))
print(f"end of the pulse: P_intra {100 * static:+.1f} % of its maximum, j_intra {end_j:.0e} of its maximum")
print(f"velocity form from the continued band basis against SolidResponse: {dev_sr:.0e}")
print("dP/dt form:", " ".join(f"H{q} {r:.3g}" for q, r in zip(odd_s, ratio_dP)))

fig, ax = plt.subplots()
ax.semilogy(odd, ratio_ref, "o-", label="Gaussian, 9-cycle FWHM, dP/dt (section 3)")
ax.semilogy(odd_s, ratio_05, "s--", label=r"$\sin^2$, 8 cycles, 0.5 V/A, velocity form")
ax.semilogy(odd_s, ratio_dP, "x:", label=r"$\sin^2$, 8 cycles, 0.5 V/A, dP/dt")
ax.semilogy(odd_s, ratio_03, "^-.", label=r"$\sin^2$, 8 cycles, 0.3 V/A, velocity form")
ax.axhline(1.0, color="k", lw=1)
ax.axvline(q_gap, color="k", ls=":", lw=1)
ax.set(xlabel="harmonic order", ylabel="interband / intraband", title="Interband emission dominates above the gap")
ax.legend(fontsize=7)
fig.tight_layout()

# %% [markdown]
# The strong-field batch as `viz.draw` draws it: the intraband and the interband intensities of the odd orders
# H1-H25, sample 1 at 0.5 V/Å (solid) and sample 2 at 0.3 V/Å (dotted). Above the gap order 8.7 the interband part
# dominates: at H9 the two are comparable (ratios 0.91 and 3.85), and from H11 on the interband part lies more than
# a decade above the intraband one, up to three decades at the top orders (1150 at H21 for 0.5 V/Å), except H17 at
# 0.5 V/Å (2.8), as the ratios printed above say. The badge reads "? no validity statement".

# %%
viz.draw(bs, mean=False)

# %% [markdown]
# The picture holds for the shorter pulse. At 0.3 V/Å the split is clean: interband emission is 49 to 1100 times the
# intraband emission at every odd order above $1.2\,q_\mathrm{gap}$, and below $0.9\,q_\mathrm{gap}$ the intraband
# current dominates. At 0.5 V/Å interband emission dominates H11-H25 by factors of 37 to 1150 except at H17, where it
# has a spectral minimum and leads only 2.8-fold; below the gap the intraband current dominates H1-H5, while at H7 the
# two parts are comparable (2.0). The two conventions agree within 20 % at every odd order from H11 to H25 except H17
# (a factor 1.6); they differ more at the gap (H9, a factor 1.7) and most at the fundamental (a factor 5), where the
# interband part is small. The
# polarization the carriers keep after the pulse, 2 % of its maximum, radiates nothing: the intraband current has
# ended to $2\times10^{-14}$ of its peak.

# %% [markdown]
# ## 6. What this model does not reproduce
#
# Ghimire et al. measured a cutoff near H25 at about 0.6 V/Å that grows linearly with the field. Where does the
# one-line model's spectrum end? `saturation.single_shot_scan` computes, per peak field, the odd orders up to H61 and
# the end of each part: the highest order within 2.5 decades of the strongest order above the gap.

# %%
from ultrafastq.solids.saturation import single_shot_scan

scan = single_shot_scan(zno, wz, [0.3, 0.6], list(range(1, 62, 2)), validity=False)
for row in scan:
    print(f"{row['field_vpa']} V/A: the full spectrum ends at H{row['end']:.1f}, the interband part at "
          f"H{row['end_interband']:.1f}, the intraband part at H{row['end_intraband']:.1f}")
print(f"maximum-gap order H{q_top:.1f}")

# %% [markdown]
# The end does not grow with the field: from 0.3 to 0.6 V/Å it stays near the maximum-gap order H31, a ceiling of
# the band structure, and at 0.6 V/Å it lies at H29.1, above the measured H25. The validation suite reports that end
# against the range H21-H29 stated before the comparison as a limit of validity
# (`solids/cutoff_against_ghimire_2011`; see `docs/capabilities.md`): the one-line
# model does not reproduce the measured cutoff or its growth. Use it for the mechanisms and comparisons above, not
# for the measured cutoff of ZnO. Its carrier density is also far above that of the real crystal: half of the
# electrons of one line excited by one pulse is far beyond breakdown, because one line through the smallest gap with
# $T_2 = 1$ fs overstates the excitation. Notebook 4.12 takes the zone average without dephasing for the breakdown
# criterion.

# %% [markdown]
# ## Checks
#
# The effective mass within 10 % of the measured value (record `solids`), the band-basis SBE against the reference
# solver (below $10^{-5}$) and the per-cent effect of the residual area, the intraband/interband split of the reference
# pulse (interband/intraband above 3 at every odd order beyond $1.2\,q_\mathrm{gap}$, below 1 under
# $0.9\,q_\mathrm{gap}$, above 10 at the record's orders H11, H15, H19, H21, H25), the perturbative exponents (within
# 0.02 of 1 and 3), the $\sin^2$ shots (at 0.3 V/Å above 10 beyond $1.2\,q_\mathrm{gap}$ and below 1 under
# $0.9\,q_\mathrm{gap}$; at 0.5 V/Å above 10 at every such order but H17, which stays above 1, and below 1 at H1-H5),
# the continued band basis equal to `SolidResponse`, the two conventions (within 25 % from H11 up except H17, within a
# factor 1.7 there), the static polarization that radiates nothing, and the ends near the maximum-gap order.

# %%
assert abs(m_star / 0.24 - 1) < 0.1
assert abs(g_lo * EV - 3.3) < 1e-3 and abs(g_hi * EV - 11.84) < 0.01
assert d_intra < 1e-5 and d_pol < 1e-5 and 0.005 < d_zero < 0.2
assert np.min(ratio_ref[odd > 1.2 * q_gap]) > 3 and np.max(ratio_ref[odd < 0.9 * q_gap]) < 1
assert np.min(ratio_ref[np.isin(odd, [11, 15, 19, 21, 25])]) > 10
assert abs(expo[0] - 1) < 0.02 and abs(expo[1] - 3) < 0.02
assert abs(weak.decay_time - np.log(1e6) * zno.T2) < 1e-9 and bs.meta["end_current_fraction"] < 1e-9
above, below = odd_s > 1.2 * q_gap, odd_s < 0.9 * q_gap
assert np.min(ratio_03[above]) > 10 and np.max(ratio_03[below]) < 1
assert np.all((ratio_05[above] > 10) | (odd_s[above] == 17)) and ratio_05[odd_s == 17][0] > 1 and np.max(ratio_05[odd_s <= 5]) < 1
assert dev_sr < 1e-9
off17 = above & (odd_s != 17)
assert np.max(np.abs(np.log(ratio_dP[off17] / ratio_vel[off17]))) < np.log(1.25)
assert abs(np.log(ratio_dP[odd_s == 17][0] / ratio_vel[odd_s == 17][0])) < np.log(1.7)
assert abs(static) > 0.01 and abs(end_j) < 1e-10
end06 = next(r for r in scan if r["field_vpa"] == 0.6)
assert 25 < end06["end"] < q_top and all(abs(r["end_interband"] - q_top) < 3 and r["end_intraband"] < 20 for r in scan)
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A registry material carries its band model, dephasing, references and cell data; ZnO's effective mass lies 9 %
#   below the measured one.
# - The band-basis SBE reproduces the reference two-band solver to $10^{-7}$; a pulse's residual area matters at the
#   per-cent level.
# - Interband emission dominates above the gap and intraband emission below it, for the long Gaussian pulse of the
#   reference and for eight-cycle $\sin^2$ pulses, whichever of the two conventions defines the interband current; at
#   0.5 V/Å single orders (H17 above the gap, H7 below it) are closer.
# - `SolidResponse` makes a crystal a response model with harmonic, intraband, interband and population observables:
#   amplitudes of the whole emission, computed from the current with the field-free decay of the coherences, so that
#   the static polarization a strong shot leaves behind radiates nothing; its weak-field limit is perturbative.
# - The one-line model's spectrum ends near the maximum-gap order H31 from 0.3 to 0.6 V/Å, not at the measured H25.
# - Next: [4.4 Published materials](04_published_materials.ipynb); dephasing in detail in
#   [4.5](05_dephasing.ipynb).
