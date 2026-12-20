# Long-running simulations for the fourth review round

This file lists what the fixes of Referee D's report need from a cluster.

## B1. The slope of the 3D hydrogen ensemble end (Referee D, M1)

**Purpose.** R1 now states the flatness of the clamp by R, the rise of the ensemble end over the rise of the coherent end. Two facts leave the 3D value open:
- With stratified nodes, three-dimensional hydrogen gives R = 0.66, 0.90 and 1.14 with 24, 32 and 48 nodes over 0.31–0.52 I_sat. The single ends are not node-converged: they spread by 7–13 orders.
- The strong-field models are measured over 0.35–0.7 I_sat, and 3D has no mean at 0.7 I_sat.

**Runs** (3D hydrogen, single-mode BSV, 8 cycles, 800 nm; round-1 to round-3 Qprop pipeline; grid rules of rounds 1–3):
1. **Importance-sampled node sets** at 1.5, 2.0 and 2.5×10¹⁴ W/cm².
   - Draw 32 intensities from a Gamma law with the target shape (single mode, a = 1/2) and a scale 2.5 times the target's, and weight them by P/Q.
   - Run two independent replicas per mean.
   - Accept when the replicas' ends agree within 1 order. Otherwise add a third replica or double n.
2. **A mean at 0.7 I_sat (3.35×10¹⁴ W/cm²)** with the same importance-sampled construction, so that R is measured over 0.35–0.7 I_sat as in the models.
   - The strongest intensities reach about 2–2.5×10¹⁵ W/cm², beyond the validated grid rules.
   - Use l_max 250, Δt 0.0025, r_abs = 3α and width 250 above 1.5×10¹⁵.
   - Run a convergence pair (l_max 300; Δt 0.00125) at the strongest node.
   - Use at least 800 samples per cycle, so the end is not capped at the top of the computed range.
3. **Post-processing.** Ensemble spectrum as the weighted sum; −25 dB end with the library measure; bootstrap over the replicas for the uncertainty of each end; then R over 0.35–0.7 I_sat (interpolating the coherent end at 0.35 and 0.7 I_sat from the round-1 runs, with new coherent runs at 1.17 and 3.35×10¹⁴ if needed).

**Cost.**

| Part | Runs | Core-hours |
|---|---|---|
| 1.5–2.5×10¹⁴ (2 replicas × 32 nodes per mean) | 192 | 150 |
| 3.35×10¹⁴, below 1.5×10¹⁵ | 64 | 80 |
| 3.35×10¹⁴, above 1.5×10¹⁵ (15–40 h each) | about 10 | 250 |
| Convergence pair | 2 | 60 |
| **Total** | about 270 | **about 540** |

With the native GPU solver of Pillar B1, this would take a few GPU-hours.

**Report back.**
- Per mean and replica: the ends, ensemble ionization and effective sample size.
- R for 3D with its uncertainty.
- The convergence pair.

**Status.** Not yet run. The paper states R for 3D at 24–48 stratified nodes (0.66–1.14) and that the 3D end is not flat at that resolution.

## B2. Argon in three dimensions (Referee D, M5)

**Purpose.** The observable extension in argon depends on the argon rate model: 6–39 orders across the s-state ADK form, per-orbital and closed-shell p rates with PPT. It also rests on the flat clamp that all three give. For hydrogen, the rates closest to three dimensions do not give a flat end. An argon reference in three dimensions decides which rate model, and whether a flat clamp, holds for argon.

**Runs.** Qprop with an argon single-active-electron potential (Muller or Tong–Lin; stored with its reference), 3p initial state.
- m = 0 and m = ±1 separately (m is conserved for linear polarization), combined with two electrons per orbital, as in `p_state_static_rate`.
- 800 nm, 8 cycles; the round-1 grid rules scaled to argon.
1. **Saturation curve:** 24 intensities from 5×10¹³ to 1.5×10¹⁵ W/cm², ground-state depletion and single-atom ends.
2. **Calibration:** fit a correction factor K(F) to each rate model's depletion curve, then recompute the argon clamp and observability with the calibrated rates. The recomputation is local and takes minutes.
3. **Flatness:** single-mode BSV ensembles at 0.35, 0.5 and 0.7 I_sat, with 24 stratified nodes (importance sampling as in B1 if available), for R in 3D.

**Cost.**

| Part | Runs | Core-hours |
|---|---|---|
| Saturation curve (24 intensities × 2 m values, 0.1–3 h each) | 48 | 60 |
| Ensembles (3 means × 24 nodes × 2 m values, strongest nodes 5–15 h) | 144 | 200 |
| **Total** | about 190 | **about 260** |

**Status.** Not yet run. The paper gives the argon numbers as a range over the three rate models and states that none is anchored in three dimensions.

## Bundle (prepared)

`cluster_bundle_round4.zip` with the prompt `CLAUDE_CODE_CLUSTER_PROMPT_ROUND4.md`. Both tasks run in the Qprop pipeline of rounds 1–3 (`~/cluster_bundle_v2_38`).

**B1, as prepared** (a refinement of the plan above).
- **Means and nodes.** Means exactly at 0.35, 0.5 and 0.7 I_sat, so R and the level need no interpolation. 25 nodes per set in CDF strata: 16 bulk, 8 geometric tail and 1 last stratum at u = 0.9995. Two independent replicas per mean, with the weights equal to the stratum probabilities (unbiased).
- **Cap and resolution.** Cap at 2.5×10¹⁵ W/cm² (12 capped nodes, one run). 800 samples per cycle, so the end cannot sit at the top of the computed range. Runs go to `runs_b4/`.
- **Runs and cost.** 141 runs, about 350 core-h, plus a convergence pair at the cap (about 60).
- **Acceptance.** A pipeline rerun of the round-1 run at 10¹⁴ W/cm². Replicas must agree within 1 order at each mean; otherwise a third replica is run.

**B2, as prepared.**
- **Model.** Tong–Lin argon potential (Muller as the alternative), 3p after 2p by imaginary-time orthogonalization, m = 0 and m = 1.
- **A local check shows the argon core needs a radial step of about 0.025** (3p at −0.6965 a.u. with the hydrogen step 0.1, −0.5827 at 0.025, −0.5797 converged; argon −0.5792). An argon run therefore costs several hydrogen runs.
- **Staging.** The acceptance fixes the potential, the radial step and the time step (field-free stationarity), compares the dipole and Ehrenfest routes, and projects the cost.
  - B2a: the saturation curve, 32 runs; always run after a passed acceptance.
  - B2b: the ensembles, 51 runs; only if projected at no more than 1,500 core-h.
- **Why the Ehrenfest route is checked.** Qprop's Ehrenfest acceleration may assume a Coulomb potential, so the argon spectra use the dipole route unless the two routes agree.

## C. Log

| Referee D issue | Long runs | Status |
|---|---|---|
| m1–m10 (minor), 2.4.39 | none (the seven-quanta grid study at spacings 0.075 and 0.05 took 2.5 and 4.3 min) | done |
| M1 (what "clamp" means), 2.4.40 | B1 above (about 540 core-h) for the 3D slope; everything else from stored data | 3D slope pending |
| M2 (common definition of the level), 2.4.41 | none: everything from stored results (3D levels interpolated at 0.35 and 0.5 I_sat) | done |
| M3 (R2(i)), 2.4.42 | none | done |
| M4 (consistency), 2.4.43 | none | done |
| M5 (observability claim), 2.4.44 | s-state ADK observability recomputed locally (22 s); B2 above for the argon 3D anchor (about 260 core-h) | argon 3D anchor pending |
| Bundle for B1 and B2 | `cluster_bundle_round4.zip` + `CLAUDE_CODE_CLUSTER_PROMPT_ROUND4.md` | ready to run |
