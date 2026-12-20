# The photon statistics of harmonics driven by bright squeezed vacuum (argon)

Produced by `docs/harmonic_statistics_runs.py` with library 2.8.8; `summary.json` and `table.md` by `docs/harmonic_statistics_summary.py`.

**Question.** Does the depletion ceiling that clamps the cutoff extension (the clamp of the paper) also limit the statistics that the harmonics inherit from a quantum driver?

**Setup.**
* **Target:** argon, Ip 15.7596 eV.
* **Driver:** 800 nm, 8 cycles (sin²), single-mode BSV with 1e12 photons.
* **Strong-field model:** p-shell PPT rates, with ground-state depletion on and off. I_sat = 3.145e14 W/cm² (90 % depletion over the pulse; ADK would give 4.90e14).
* **1D TDSE:** soft-core a = 1.189276, which gives Ip = 0.579155. Its own I_sat is 3.779e14 W/cm², by the same definition.
* **Harmonic state:** `qhhg.HarmonicState` on stratified Wigner samples (64 for the strong-field model, 32 for 1D) with the local normal-ordering correction. g2 intervals are central 68 % bootstrap intervals over the components.

**Results.**
* **The clamp of the inherited bunching (strong-field model).**
  * Without depletion, the orders H3–H25 inherit the heavy intensity tail of BSV: g2 = 17–44.
  * With depletion, g2 = 2.3–5.9, which is 8–28 % of the undepleted value at the same intensity.
  * It falls further with the mean intensity: H11 is 4.85, 3.73 and 2.96 at 0.35, 0.5 and 0.7 I_sat.
* **The 1D TDSE** (depletion built in), at 0.5 of its own I_sat: g2 = 6.41 (H3), 5.04 (H11), 6.17 (H21), against 2.73, 3.73 and 4.75 for the strong-field model with depletion and 23–34 without. At 0.42 of its own I_sat (the strong-field model's 0.5 I_sat in W/cm²) the 1D values are higher (H11 15.7). The two models agree that depletion clamps the bunching to a few. The 1D values are 1.3–2.3 times higher.
* **Squeezing.**
  * The squeezing coefficient lambda_min(K) is positive for every order and configuration, in both models. Here the quadrature covariance is exactly 1/2 I + g² K in the coupling g. So a single atom's harmonics under BSV carry excess noise in every quadrature and are never squeezed: the inherited phase-insensitive noise exceeds the normal-ordering correction.
  * Depletion lowers the excess noise as well (H3 at 0.5 I_sat: 26 times).
  * The absolute scales of the two models differ with their dipole normalization; only signs and trends compare.

**Precision.** The undepleted g2 values have wide, skewed bootstrap intervals (e.g. 29.2 [10.4, 32.5]): with 64 samples the heavy BSV tail is sparsely sampled, so their magnitudes are uncertain. The depleted values are well determined. The two sets of intervals are separated at every order and intensity (e.g. H5 at 0.35 I_sat: [6.3, 11] against [12.5, 45]), so the clamp itself is robust.

**Scope.** These are single-emitter results; the macroscopic medium is the subject of the collective questions, and the
3D TDSE that of the photoelectron and bunching runs of 2026-10-10.