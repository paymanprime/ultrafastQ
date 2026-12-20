# Claude Code prompt: round-4 cluster runs for ultrafastQ 2.4.44

You are running simulations on the Princeton Della cluster (SLURM; account `ACCOUNT`, partition `cpu`) for the ultrafastQ library, version 2.4.44 (package v2.60). The bundle `cluster_bundle_round4.zip` is in your working directory.

The Qprop 3D pipeline of rounds 1–3 is still in `~/cluster_bundle_v2_38`, with:
- the Qprop 3.2 build (`tdse/qprop/qprop_v3.2`);
- the hydrogen drivers (`tdse/qprop/uq`) and the adapter (`tdse/adapter.py`, with the > 1.2×10¹⁵ W/cm² band of round 2);
- the round-1 runs (`runs/`);
- the round-2 convergence tool (`tdse/qprop/b2_convpair.py`).

Both tasks of this round run there.

Work through the tasks in the order below. Then:
- write `cluster_results_round4.md` from `report/cluster_results_round4_TEMPLATE.md`;
- run `summarize_round4.py`;
- pack `results_round4_bundle.zip`.

Every number you report must come from a file this run produced.

## Rules (as in rounds 2 and 3)

1. **Do not modify the library.** If you find a bug, stop that task, describe it in §3 of the report, and continue with the others.
2. **Do not tune results.** The acceptance criteria are fixed. Report surprising numbers as they are, with the diagnostics you ran.
3. **Scripts.** Change the bundle's scripts only to adapt them to the site; keep the original as `<name>.orig`. The C++ argon drivers may need compile fixes; record any change in §3.
4. **One core per run,** with `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=NUMBA_NUM_THREADS=1`.
5. **Restartable runs.** Every run writes its own directory and is skipped if its `meta.json` exists. After a failure, regenerate the list and resubmit. Never delete finished outputs.
6. **Stop rules.**
   - If `check_env_round4.py` does not print `ENVIRONMENT OK`, stop.
   - If the B1 pipeline check fails, stop B1.
   - If the B2 acceptance fails, stop B2.
   - The other task continues in both cases.
7. **Cost gate for B2.** After the B2 acceptance, read the cost projection in `task_argon/accept_argon.json`. Run B2a in any case if the acceptance passed. Submit B2b only if the projected B2b cost is at most 1,500 core-hours; otherwise stop after B2a and report the projection.
8. **Della specifics** (rounds 2 and 3).
   - Jobs of at most 1 h go to QOS `test`, which runs only 2 jobs per user: give every array `--time` above 1 h.
   - The per-user limit is 1,000 submitted jobs, counting array elements.
   - `module load anaconda3/2025.12` must come before `set -u`.
   - Keep at most about 100 concurrent tasks (`%100`).
   - Export `NUMBA_CACHE_DIR` before submitting.

## Bundle contents

| Path | Purpose |
|---|---|
| `ultrafastq_v2_60.zip` | the library (2.4.44) |
| `common/check_env_round4.py` | environment check (version, two reference values, timing) |
| `taskB1_tdse3d_is/` | `nodes_b1.py` (importance-stratified node sets and run lists by band), `slurm_b1_array.sh` (Della), `post_b1.py` (ends, replicas, level, c, flatness R) |
| `taskB2_argon3d/` | `uq_argon/` (argon Qprop drivers and Makefile); `adapter_argon.py`, `run_one_argon.py`; `accept_argon.py`; `lists_b2.py`; `slurm_b2_array.sh`; `post_b2a.py`, `post_b2b.py` |
| `summarize_round4.py` | collects everything into `results/summary_round4.{json,md}` |
| `reference/` | stored 3D record, flatness and common-level data, argon points and observability, argon potentials with a local check |
| `report/cluster_results_round4_TEMPLATE.md` | the report to fill |

## Background

The paper states that ground-state depletion **bounds** the cutoff extension that bright squeezed vacuum (BSV) gives HHG:
- The level sits at the single-atom end of c·I_sat (I_sat at 90 % depletion; the level is the mean of the ensemble ends at 0.35 and 0.5 I_sat).
- Whether the ensemble end is **flat** in the mean intensity depends on the rate. The flatness is measured by R = (rise of the ensemble end over 0.35–0.7 I_sat)/(rise of the coherent end): 0 is flat, 1 is none.

Two points remain open.

**B1: the 3D hydrogen slope.**
- With CDF-stratified nodes, the 3D ensemble ends at 0.31–0.52 I_sat spread by 7–13 orders across 16, 24, 32 and 48 nodes without converging.
- R is 0.66, 0.90 and 1.14 for 24, 32 and 48 nodes.
- The strongest nodes decide the −25 dB end, and their placement moves it.
- There is no 3D mean at 0.7 I_sat.

B1 replaces the equal-probability nodes by an importance-stratified design with two independent replicas, at exactly 0.35, 0.5 and 0.7 I_sat.

**B2: argon in three dimensions.**
- The argon numbers of the paper come from three rate models (s-state ADK, per-orbital and closed-shell p rates with PPT). They put the observable extension at 6–39 orders, and all three give flat clamps (R ≤ 0.07).
- None of them is anchored in three dimensions. For hydrogen, the rates closest to 3D are not flat (R = 0.95).

B2 computes 3D argon (single active electron, 3p): the saturation curve, which fixes which rate model holds for argon (B2a), and then the flatness (B2b).

## Step 0: environment

```bash
mkdir -p ~/uq_round4 && cd ~/uq_round4 && unzip cluster_bundle_round4.zip && cd cluster_bundle_round4
module load anaconda3/2025.12
python -m venv ../venv && source ../venv/bin/activate
pip install --upgrade pip && pip install ./ultrafastq_v2_60.zip numba scipy
export NUMBA_CACHE_DIR=$HOME/uq_round4/numba_cache && mkdir -p $NUMBA_CACHE_DIR
srun -A ACCOUNT -p cpu -n1 -c1 -t 01:10:00 python common/check_env_round4.py
# copy the task folders into the round-1 directory
cp -r taskB1_tdse3d_is ~/cluster_bundle_v2_38/task4_clamp3d/b1
cp -r taskB2_argon3d ~/cluster_bundle_v2_38/task_argon
cp -r taskB2_argon3d/uq_argon ~/cluster_bundle_v2_38/tdse/qprop/uq_argon
cd ~/cluster_bundle_v2_38 && mkdir -p logs results_round4 runs_b4 runs_argon
```

The SLURM scripts activate `~/uq_round4/venv`. Put the output of the check in §0 of the report.

## Task B1: 3D hydrogen with importance-stratified nodes (about 350 core-h, plus about 60 for the convergence pair)

**Design** (`nodes_b1.py`).
- The single-mode BSV intensity law is Gamma(1/2, 2⟨I⟩).
- Its CDF variable u is split into:
  - 16 equal bulk strata on [0, 0.9];
  - 8 tail strata on [0.9, 0.999] with 1 − u geometric from 0.1 to 10⁻³;
  - a last stratum [0.999, 1] represented at u = 0.9995.
- Each replica draws one uniform point per stratum (replica r uses seed r); a node's weight is its stratum's probability. The weighted ensemble spectrum is then an unbiased estimate of the BSV average, and two replicas give an honest error.
- Intensities above 2.5×10¹⁵ W/cm² are set to 2.5×10¹⁵ and flagged (weight 10⁻³ per set).
- Means: 0.35, 0.5, 0.7 × 4.786×10¹⁴ W/cm² = 1.675, 2.393, 3.350×10¹⁴ W/cm². Coherent runs at the three means are included.
- All runs use 800 samples per cycle, so that the Nyquist order (H400) lies above the three-step cutoff of the strongest node (about H314 at 2.5×10¹⁵). In round 3 the strongest node sat at the top of the range (H199.9 at 400 samples per cycle).
- All runs go to `runs_b4/`, so no run of rounds 1–3 is reused.

**Step 1: pipeline check (acceptance).**
- Rerun one round-1 intensity into `runs_b4/`:

  ```bash
  UQ_RUNS=$PWD/runs_b4 python tdse/run_one.py --backend qprop --intensity 1.000000e+14 --samples-per-cycle 800
  ```

  Its P_ground and −25 dB end must agree with `runs/I_1.000000e+14` (P_ground 0.98383), within 10⁻⁶ in P_ground and 0.1 order in the end.
- Compute the end of both runs with `uq_bridge.minus25_end` on spectra resampled at 800 samples per cycle for the new run and 400 for the old; below H200 the two sampling rates give the same end.

**Step 2: node sets and runs.**

```bash
export UQ_RUNS=$PWD/runs_b4
python task4_clamp3d/b1/nodes_b1.py           # 6 node sets, 141 runs; prints the cost by band
for b in 1 2 3 4; do
  N=$(grep -cv '^\s*\(#\|$\)' task4_clamp3d/b1/runlist_b1_band$b.txt); [ "$N" -gt 0 ] || continue
  T=$( [ $b = 1 ] && echo 01:30:00 || ( [ $b = 2 ] && echo 03:00:00 || ( [ $b = 3 ] && echo 08:00:00 || echo 36:00:00 ) ) )
  sbatch --array=0-$((N-1))%100 --time=$T task4_clamp3d/b1/slurm_b1_array.sh task4_clamp3d/b1/runlist_b1_band$b.txt
done
```

The run lists are sorted strongest first. The 12 capped nodes all sit at 2.5×10¹⁵ W/cm², so they are one run.

**Step 3: convergence pair at the cap** (2.5×10¹⁵ W/cm², strongest node).
- Run the variants l_max 300 (Δt 0.005) and Δt 0.0025 (l_max 200) with `tdse/qprop/b2_convpair.py`, adapted to 800 samples per cycle; keep the original as `.orig`.
- **Accept** if the −25 dB end moves by less than 1 order and 1 − P_ground by less than 1 % relative.
- **If a variant fails,** rerun every node above 1.64×10¹⁵ W/cm² with the passing grid and report both.

**Step 4: post-processing.**

```bash
python task4_clamp3d/b1/post_b1.py --runs runs_b4 --round1-runs runs --out results_round4/b1_importance.json
```

**Acceptance of the result.**
- At each mean the two replicas' ends agree within 1 order.
- If they do not, run a third replica for that mean (`nodes_b1.py --x <x> --replicas 3 --seed0 1`; only the new runs are listed) and report all three.
- Report R with the replica values, the level, c, the extension, and the end without the capped stratum.

## Task B2: argon in three dimensions (about 1–3 core-h acceptance; B2a and B2b as projected)

**Model.** Single active electron in the Tong–Lin argon potential (Muller as the alternative), 3p orbital.
- Imaginary-time propagation finds 2p and then 3p (`initial-nr 1`).
- m = 0 and m = 1 are separate runs; m is conserved for linear polarization, and m = −1 equals m = 1.
- Velocity gauge, the library's pulse, the hydrogen grid bands, with the radial step and time step from the acceptance.

**The argon core needs a much finer radial grid than hydrogen.** A local Numerov check (`reference/argon_potentials.json`) puts the 3p level at −0.6965 a.u. with Δr = 0.1 (the hydrogen grid), −0.6007 at 0.05, −0.5827 at 0.025, and −0.5797 converged (argon: −0.5792). Argon runs therefore cost several hydrogen runs.

**Step A: build and acceptance.**

```bash
cd ~/cluster_bundle_v2_38/tdse/qprop/uq_argon && make && cd ~/cluster_bundle_v2_38
export UQ_RUNS_ARGON=$PWD/runs_argon
sbatch -A ACCOUNT -p cpu -n1 -c1 --time=06:00:00 --wrap "module load anaconda3/2025.12; source ~/uq_round4/venv/bin/activate; python task_argon/accept_argon.py" -o logs/accept_argon.out
```

`accept_argon.py` works through four checks in order:
1. The 3p energy for both potentials at Δr = 0.05, 0.025, 0.0125. It accepts the first potential (Tong–Lin first) and the coarsest Δr within 0.004 of −0.5792 and within 0.002 of the Δr/2 value.
2. The m = 1 energy equals m = 0.
3. Field-free stationarity decides the time step (the largest of 0.05, 0.02, 0.01 with |⟨3p|ψ(τ)⟩|² ≥ 0.999).
4. A weak-field run at 10¹⁴ W/cm² compares the dipole and Ehrenfest routes and gives the cost projection.

**Stop rules.**
- If the script stops, stop B2 and report `accept_argon.json`.
- If the two routes disagree by more than 1 order, keep the dipole route (the default in the post-processing) and report it. Qprop's `accel_z` may assume a Coulomb potential.

**Step B2a: saturation curve (32 runs).**

```bash
python task_argon/lists_b2.py sat
N=$(grep -cv '^\s*\(#\|$\)' task_argon/runlist_b2a.txt)
sbatch --array=0-$((N-1))%100 --time=48:00:00 task_argon/slurm_b2_array.sh task_argon/runlist_b2a.txt
python task_argon/post_b2a.py           # after all runs: results_round4/b2a_saturation.json
```

It reports:
- the 3D argon I_sat (closed shell P₀²P₁⁴ and per orbital);
- the single-atom ends;
- the library's s-state ADK and closed-shell p + PPT rates on the same pulse, with their I_sat and the rms difference of log-depletion.

**Step B2b: ensembles (51 runs; only under the cost gate of rule 7).**

```bash
python task_argon/lists_b2.py ens        # uses I_sat (closed shell) from B2a; 16-node sets at 0.35, 0.5, 0.7 I_sat, m = 0
N=$(grep -cv '^\s*\(#\|$\)' task_argon/runlist_b2b.txt)
sbatch --array=0-$((N-1))%100 --time=48:00:00 task_argon/slurm_b2_array.sh task_argon/runlist_b2b.txt
python task_argon/post_b2b.py            # results_round4/b2b_argon_ensembles.json: ends, R, level, c
```

## Step 5: report

```bash
cd ~/uq_round4/cluster_bundle_round4 && python summarize_round4.py --dir ~/cluster_bundle_v2_38/results_round4 --accept ~/cluster_bundle_v2_38/task_argon/accept_argon.json
```

Fill `cluster_results_round4.md` from the template; paste the summary tables verbatim. Pack `results_round4_bundle.zip` with:
- `cluster_results_round4.md` and `results/summary_round4.{json,md}`;
- `~/cluster_bundle_v2_38/results_round4/`;
- the node files (`nodes_b1.json`, `nodes_b2b.json`) and the run lists;
- `task_argon/accept_argon.json` and `argon_config.json`;
- the `meta.json` of every new run (not the `acc.npz`, except for the convergence pair and the three coherent references of B1);
- the SLURM logs.

**If B1 or B2 cannot finish within the allocation,** report it as partial, with what finished and the projected remainder.
