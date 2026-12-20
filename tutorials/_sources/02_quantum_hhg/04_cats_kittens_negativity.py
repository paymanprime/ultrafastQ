# %% [markdown]
# The conditioned states of notebook 2.3 are not Gaussian, but they are finite sums of Gaussians in phase space.
# `ultrafastq.nongaussian` represents a single-mode state exactly as a linear combination of Gaussians (LCoG): each
# component carries a complex weight, a complex mean (the cross terms $|\alpha_i\rangle\langle\alpha_j|$ of a
# superposition) and a polynomial prefactor (which Fock-one-type states need). The representation is exact for the
# cats and kittens conditioned on high-harmonic generation (HHG; Lewenstein et al., Nat. Phys. 17, 1104 (2021)),
# for coherent-state superpositions
# (Stammer et al., PRX Quantum 4, 010201 (2023)) and for photon-subtracted and photon-added squeezed states (Biswas and
# Agarwal, Phys. Rev. A 75, 032104 (2007)); Gaussian channels such as loss act on it in closed form. Its cost grows
# with the number of components, not with a Fock dimension.
#
# The Wigner function $W(x, p)$ (quadratures with vacuum variance 1/2) of a classical mixture of Gaussian states is
# non-negative. Negativity, quantum non-Gaussianity (QNG: a state that is no mixture of Gaussian states) and the
# stellar rank (the number of photon additions it takes, beyond Gaussian operations) are increasingly strict
# measures of how far a state is from the Gaussian world.
#
# **You will learn**
# - how to build the HHG cat and the kitten exactly, and check them against `qed` and the closed forms;
# - the photon statistics of a coherent-state superposition, which distinguish it from a mixture;
# - photon subtraction and addition on squeezed vacuum, and the invariant $W(0) = -1/\pi$;
# - how loss erodes the negativity, and where it vanishes;
# - the witnesses: negativity volume, Mari-Eisert, QNG, stellar rank, and the Gaussian-breakdown diagnostic;
# - the phase sensitivity (quantum Fisher information) of kittens and cats.
#
# Library modules used: `ultrafastq.nongaussian`, `ultrafastq.qed`, `ultrafastq.viz`.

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
# ## 1. The HHG cat as an exact sum of Gaussians
#
# `nongaussian.conditioned_cat_state(alpha, delta_alpha)` builds $|\phi\rangle \propto |\alpha+\delta\alpha\rangle -
# \zeta|\alpha\rangle$, $\zeta = \langle\alpha|\alpha+\delta\alpha\rangle$, as a `SumOfGaussians` and classifies its
# regime from $|\zeta|$. Its Wigner function agrees with the coherent-superposition route of `qed.conditioned_cat` (a
# different construction) to round-off.

# %%
from ultrafastq.nongaussian import conditioned_cat_state
from ultrafastq.qed import conditioned_cat

xv = np.linspace(-4.5, 4.5, 201)
alpha, dalpha = 0.7, 0.9
cat = conditioned_cat_state(alpha, dalpha)
st = cat["state"]
print(f"zeta = {cat['zeta'].real:.4f}, regime: {cat['regime']}")
print(f"norm = {st.norm():.12f}, <n> = {st.mean_photon_number():.4f}, min W = {st.wigner_minimum():.4f}")
W = st.wigner(xv, xv)                                         # W[i, j] = W(x_i, p_j)
W_qed = conditioned_cat(alpha, dalpha).wigner(xv, xv).T      # the qed route returns rows p, columns x
print(f"largest difference to qed.conditioned_cat: {np.max(np.abs(W - W_qed)):.1e}")

# %% [markdown]
# The driver before and after the conditioning, drawn by the `conditioning` view at the notebook's $\alpha = 0.7$
# and $\delta\alpha = 0.9$ from the coherent-superposition route of `qed`: the displaced coherent state
# $|\alpha + \delta\alpha\rangle$ and the conditioned cat, each against the 1/e contour of the input state
# $|\alpha\rangle$.

# %%
viz.mechanism(name="conditioning", alpha=alpha, delta_alpha=dalpha)

# %% [markdown]
# The same cat from the other construction, the `SumOfGaussians` of `conditioned_cat_state`, drawn by the
# `phase_space` view (which reads its rows-as-$x$ convention): the same state, as the round-off difference above
# says, against the vacuum's 1/e contour.

# %%
viz.mechanism(st, "phase_space")

# %% [markdown]
# ## 2. The kitten and its closed form
#
# For $\delta\alpha \to 0$ the conditioned state becomes $(\hat a^\dagger - \alpha^*)|\alpha\rangle = D(\alpha)|1\rangle$,
# whose Wigner function is $W(\beta) = \frac{1}{\pi}(4|\beta - \alpha|^2 - 1)e^{-2|\beta-\alpha|^2}$, with
# $W(\alpha) = -1/\pi$ and $\langle n\rangle = |\alpha|^2 + 1$.

# %%
from ultrafastq.nongaussian import kitten_state, kitten_wigner_reference

a = 0.9
kit = kitten_state(a)
dev = np.max(np.abs(kit.wigner(xv, xv) - kitten_wigner_reference(xv, xv, a)))
W_centre = kit.wigner(np.array([np.sqrt(2) * a]), np.array([0.0]))[0, 0]
print(f"largest deviation from the closed form: {dev:.1e}")
print(f"W at the centre: {W_centre:.10f} (-1/pi = {-1 / np.pi:.10f}); <n> = {kit.mean_photon_number():.4f} "
      f"(|alpha|^2 + 1 = {a**2 + 1:.4f})")

# %% [markdown]
# The kitten $D(0.9)|1\rangle$ drawn by the `phase_space` view: the ring of a single photon around its displaced
# centre, where $W = -1/\pi$; the view prints $\pi W$ at the origin of phase space, not at that centre.

# %%
viz.mechanism(kit, "phase_space")

# %% [markdown]
# ## 3. Photon statistics: a superposition is not a mixture
#
# The photon-number law of a coherent-state superposition,
# $P(n) \propto |\sum_i c_i e^{-|\alpha_i|^2/2}\alpha_i^n/\sqrt{n!}|^2$, carries interference that a mixture of the
# same coherent states does not. `css_photon_distribution` evaluates it in closed form;
# `photon_number_distribution` computes the same law from the Wigner function of any `SumOfGaussians`, overlapping it
# with the Fock-state Wigner functions: two routes that must agree. The conditioned cat here is sub-Poissonian
# (Mandel $Q < 0$).

# %%
from ultrafastq.nongaussian import css_photon_distribution, css_photon_moments, photon_number_distribution

amps, coeffs = [alpha + dalpha, alpha], [1.0, -cat["zeta"]]
pn_cat = css_photon_distribution(amps, coeffs, n_max=14)
pn_wig = photon_number_distribution(st, n_max=14)
mom = css_photon_moments(amps, coeffs)
w_mix = np.array([1.0, abs(cat["zeta"]) ** 2]) / (1.0 + abs(cat["zeta"]) ** 2)
pn_mix = w_mix[0] * css_photon_distribution([alpha + dalpha], [1.0], n_max=14) + \
    w_mix[1] * css_photon_distribution([alpha], [1.0], n_max=14)
print(f"P(n) two routes: largest difference {np.max(np.abs(pn_cat - pn_wig)):.1e}")
print(f"cat: <n> = {mom['mean_n']:.4f}, Var n = {mom['var_n']:.4f}, Mandel Q = {mom['mandel_q']:+.4f}")

n = np.arange(15)
fig, ax = plt.subplots()
ax.bar(n - 0.2, pn_cat, 0.4, label="conditioned cat (superposition)")
ax.bar(n + 0.2, pn_mix, 0.4, label="mixture of the two coherent states")
ax.set(xlabel="photon number n", ylabel="P(n)", title="Interference in the photon-number law")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 4. Photon subtraction and addition on squeezed vacuum
#
# Subtracting a photon from squeezed vacuum $S(r)|0\rangle$ ($\hat a$, success weight $\langle n\rangle = \sinh^2 r$)
# and adding one ($\hat a^\dagger$, weight $\langle n\rangle + 1 = \cosh^2 r$) give the same normalized state, a
# squeezed single photon, whose Wigner function is the Biswas-Agarwal closed form with $W(0) = -1/\pi$ for every $r$.
# Notebook 2.3 met this state as the driver conditioned on one harmonic photon.

# %%
from ultrafastq.nongaussian import photon_add, photon_subtract, pssv_wigner_reference

sub_w0 = {}
for r in (0.3, 0.7, 1.2):
    sub = photon_subtract("squeezed_vacuum", r=r)
    add = photon_add("squeezed_vacuum", r=r)
    Ws, Wa = sub["state"].wigner(xv, xv), add["state"].wigner(xv, xv)
    sub_w0[r] = sub["state"].wigner(np.array([0.0]), np.array([0.0]))[0, 0]
    print(f"r = {r}: weights {sub['success_weight']:.4f} (sinh^2 r) and {add['success_weight']:.4f} (cosh^2 r); "
          f"|W_sub - W_add| = {np.max(np.abs(Ws - Wa)):.1e}; |W - Biswas-Agarwal| = "
          f"{np.max(np.abs(Ws - pssv_wigner_reference(xv, xv, r))):.1e}; W(0) = {sub_w0[r]:.6f}")

# %% [markdown]
# The squeezed single photon at $r = 0.7$, subtracted from squeezed vacuum, drawn by the `phase_space` view: the
# squeezed ellipse with a negative core, $\pi W(0, 0) = -1$ as the closed form says.

# %%
viz.mechanism(photon_subtract("squeezed_vacuum", r=0.7)["state"], "phase_space")

# %% [markdown]
# ## 5. Loss erodes the negativity
#
# A loss channel of transmission $\eta$ acts on every component in closed form (`SumOfGaussians.loss`). For a displaced
# single photon it leaves the displaced mixture $(1-\eta)|0\rangle\langle0| + \eta|1\rangle\langle1|$, whose Wigner
# minimum is $(1 - 2\eta)/\pi$: the negativity disappears at 50 % loss. `negativity_under_loss` scans the negativity
# volume; the subtracted squeezed vacuum keeps some negativity through 40 % loss.

# %%
from ultrafastq.nongaussian import negativity_under_loss

etas = np.linspace(1.0, 0.3, 15)
nul = negativity_under_loss(kit, etas)
wmin = np.array([kit.loss(e).wigner_minimum() for e in etas])
sub07 = photon_subtract("squeezed_vacuum", r=0.7)["state"]
lossy = sub07.loss(0.6)
print(f"subtracted squeezed vacuum (r = 0.7) after 40 % loss: min W = {lossy.wigner_minimum():.4f}, norm = {lossy.norm():.8f}")

fig, ax = plt.subplots()
ax.plot(etas, nul["negativity_volume"], "o-", label="negativity volume of the lossy kitten")
ax.plot(etas, -np.minimum(wmin, 0.0), "s--", label=r"$-\min W$")
ax.plot(etas, np.maximum((2 * etas - 1) / np.pi, 0.0), "k:", label=r"$(2\eta - 1)/\pi$")
ax.set(xlabel=r"transmission $\eta$", ylabel="value", title=r"Kitten $D(0.9)|1\rangle$ through loss")
ax.legend()
fig.tight_layout()

# %% [markdown]
# ## 6. Witnesses and the Gaussian-breakdown diagnostic
#
# - `negativity_volume`: $\int_{W<0}|W|$, which is $2/\sqrt e - 1$ for $|1\rangle$.
# - `mari_eisert_flag`: a non-negative Wigner function makes a state efficiently simulable (Mari and Eisert, Phys. Rev.
#   Lett. 109, 230503 (2012)); a negative one does not.
# - `qng_certify`: quantum non-Gaussianity from the click-level probabilities $(P_0, P_1)$, with the attenuation
#   depth over which it survives (notebook 2.10). The single photon stays QNG at any loss, so its depth is open-ended:
#   the scan ends at 40 dB with the state still QNG.
# - `stellar_rank_upper`: the stellar rank (Chabaud et al.) read from the representation: 0 for Gaussian states, 1 for
#   a single photon or kitten, infinite for a superposition of distinct coherent states.
# - `gaussian_breakdown_report`: is a Gaussian description adequate? It checks a state (cumulants, negativity, stellar
#   rank) or a harmonic response function of the driver quadrature (its nonlinearity over the driver's range).

# %%
from ultrafastq.nongaussian import SumOfGaussians, gaussian_breakdown_report, mari_eisert_flag
from ultrafastq.nongaussian import negativity_volume, qng_certify, stellar_rank_upper

fock1 = SumOfGaussians.fock1()
nv = negativity_volume(fock1, n_grid=901)
qng = qng_certify(fock1)
print(f"|1>: negativity volume {nv['negativity_volume']:.5f} (2/sqrt(e) - 1 = {2 / np.sqrt(np.e) - 1:.5f}), "
      f"QNG {qng['quantum_non_gaussian']} (P0 = {qng['p0']:.3f}, P1 = {qng['p1']:.3f}), depth "
      f"{qng['qng_depth_db']:.0f} dB{' or more (open-ended)' if qng['qng_depth_open_ended'] else ''}")
me = mari_eisert_flag(st)
print(f"cat: Wigner positive {me['wigner_positive']}, classically simulable {me['classically_simulable']}")
ranks = {"coherent": stellar_rank_upper(SumOfGaussians.coherent(1.0)), "kitten": stellar_rank_upper(kit),
         "cat": stellar_rank_upper(st)}
print("stellar ranks:", ranks)
reports = {"coherent state": dict(state=SumOfGaussians.coherent(1.0)), "HHG cat": dict(state=st),
           "linear response 2q": dict(response_fn=lambda q: 2 * q),
           "cubic response q + 0.8 q^3": dict(response_fn=lambda q: q + 0.8 * q**3)}
adequate = {}
for name, kw in reports.items():
    rep = gaussian_breakdown_report(**kw)
    adequate[name] = rep["gaussian_adequate"]
    print(f"{name:28s} Gaussian adequate: {str(rep['gaussian_adequate']):5s} {rep['reasons']}")

# %% [markdown]
# ## 7. Phase sensitivity of kittens and cats
#
# A pure state's quantum Fisher information for a phase rotation $e^{-i\theta\hat n}$ is $4\,{\rm Var}(\hat n)$. The
# kitten $D(\alpha)|1\rangle$ has ${\rm Var}(\hat n) = 3|\alpha|^2$, so ${\rm QFI} = 12|\alpha|^2$, above the
# $4\langle n\rangle$ of a coherent state with the same mean photon number by the factor
# $3|\alpha|^2/(|\alpha|^2+1)$.
#
# The conditioned cat is $D(\alpha)$ acting on the coherent state $|\delta\alpha\rangle$ with its vacuum component
# removed, which gives its statistics in closed form. With $s = |\delta\alpha|^2$ and $b = 1/(e^s - 1)$,
# $\langle n\rangle = |\alpha+\delta\alpha|^2 + sb$ and
#
# $$\frac{{\rm Var}\,n}{\langle n\rangle} = 1 + \frac{sb\,[2|\alpha|^2 - s(1+b)]}{|\alpha+\delta\alpha|^2 + sb}.$$
#
# The cat beats the coherent state of the same mean photon number when $2|\alpha|^2(1 - e^{-s}) > s$. A dim cat whose
# separation exceeds its amplitude does not ($\alpha = 0.9$, $\delta\alpha = 1.1$ below); a brighter one does, and for
# $|\alpha| \gg |\delta\alpha|$ the advantage is $1 + 2s/(e^s - 1)$ whatever the direction of $\delta\alpha$: 3, the
# kitten's value, at small separation, 2.16 at $|\delta\alpha| = 1$ and 1.15 at $|\delta\alpha| = 2$. Loss reduces
# the QFI (`qfi_under_loss`, the exact mixed-state value in Fock space). Stammer et al., Quantum Sci. Technol. 9,
# 045047 (2024), show that the QFI of these cats withstands photon loss, where even and odd cats decohere, and
# conclude that HHG cats of high photon number serve phase estimation.

# %%
from ultrafastq.nongaussian import cat_phase_qfi, kitten_phase_qfi, qfi_under_loss

kq = kitten_phase_qfi(1.2)
cq = cat_phase_qfi(0.9, 1.1)
print(f"kitten (alpha = 1.2): QFI = {kq['qfi']:.3f} (12|alpha|^2 = {kq['qfi_closed_form']:.3f}), "
      f"advantage over a coherent state of the same <n>: x{kq['advantage_vs_coherent']:.3f}")
print(f"cat (alpha = 0.9, delta = 1.1): QFI = {cq['qfi']:.3f}, advantage x{cq['advantage_vs_coherent']:.3f}")
scan = {(a_c, d_c): cat_phase_qfi(a_c, d_c) for a_c, d_c in ((2.0, 1.0), (4.0, 1.0), (8.0, 0.5), (8.0, 2.0), (1e3, 1.0))}
for (a_c, d_c), c in scan.items():
    print(f"cat (alpha = {a_c:g}, delta = {d_c:g}): advantage x{c['advantage_vs_coherent']:.3f} "
          f"(bright limit x{c['advantage_bright_limit']:.3f})")
qloss = {eta: qfi_under_loss(0.7, 1.0, eta)["qfi"] for eta in (1.0, 0.8, 0.5)}
print("cat QFI through loss:", {k: round(v, 3) for k, v in qloss.items()})

# %% [markdown]
# ## Checks
#
# The two routes to the cat's Wigner function and photon law; the kitten closed form; the identity of subtraction and
# addition and the Biswas-Agarwal form; $W(0) = -1/\pi$; the loss threshold $\eta = 1/2$; the witness values, with the
# open-ended QNG depth of the single photon; the stellar ranks; the breakdown verdicts; the kitten QFI
# $12|\alpha|^2$; and the cat's advantage on both sides of one, with its bright limit.

# %%
assert abs(st.norm() - 1) < 1e-10 and st.wigner_minimum() < -0.2
assert np.max(np.abs(W - W_qed)) < 1e-12
assert np.max(np.abs(pn_cat - pn_wig)) < 1e-6 and abs(pn_cat.sum() - 1) < 1e-6 and mom["mandel_q"] < 0
assert dev < 1e-12 and abs(W_centre + 1 / np.pi) < 1e-12 and abs(kit.mean_photon_number() - (a**2 + 1)) < 1e-12
assert all(abs(w0 + 1 / np.pi) < 1e-12 for w0 in sub_w0.values())
assert abs(photon_subtract("squeezed_vacuum", r=0.7)["success_weight"] - np.sinh(0.7) ** 2) < 1e-12
assert np.allclose(np.minimum(wmin, 0.0), np.minimum((1 - 2 * etas) / np.pi, 0.0), atol=1e-9)
assert np.all(nul["negativity_volume"][etas <= 0.5] < 1e-6) and np.all(nul["negativity_volume"][etas > 0.55] > 0)
assert lossy.wigner_minimum() < 0 and abs(lossy.norm() - 1) < 1e-8
assert abs(nv["negativity_volume"] - (2 / np.sqrt(np.e) - 1)) < 1e-5 and qng["quantum_non_gaussian"]
assert qng["qng_depth_open_ended"] and qng["qng_depth_db"] == 40.0
assert not me["wigner_positive"] and not me["classically_simulable"]
assert ranks == {"coherent": 0.0, "kitten": 1.0, "cat": float("inf")}
assert adequate == {"coherent state": True, "HHG cat": False, "linear response 2q": True, "cubic response q + 0.8 q^3": False}
assert abs(kq["qfi"] / kq["qfi_closed_form"] - 1) < 1e-4 and kq["advantage_vs_coherent"] > 1 and cq["advantage_vs_coherent"] < 1
assert not cq["beats_coherent"] and all(c["beats_coherent"] and c["advantage_vs_coherent"] > 1 for c in scan.values())
assert abs(scan[(1e3, 1.0)]["advantage_vs_coherent"] - (1 + 2 / (np.e - 1))) < 5e-3
assert qloss[1.0] > qloss[0.8] > qloss[0.5]
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - Cats, kittens and photon-subtracted states are exact sums of Gaussians; their Wigner functions, photon laws and
#   loss channels are closed forms.
# - The negativity of a displaced photon survives loss down to $\eta = 1/2$; a squeezed single photon keeps some
#   through 40 % loss.
# - Negativity, QNG and the stellar rank grade non-Gaussianity; `gaussian_breakdown_report` says when a Gaussian
#   description of a state or of a harmonic response is no longer adequate.
# - Next: the exact electron-photon wavefunction, which produces such states without the first-order approximation
#   ([2.5](05_single_mode_qed.ipynb)). Click detection of non-Gaussian light is in
#   [2.10](10_click_statistics.ipynb); detection and inference at large in
#   [chapter 7](../07_detection_inference_evidence/README.md).
