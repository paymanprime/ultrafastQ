# Workflows

The long runs (`docs/long_runs.md`) as Snakemake workflows, versioned with the library. Each rule is thin: it calls a
worker of `ultrafastq.workflows`, which is library code with tests.

| Workflow | What it computes | Acceptance | In place of |
|---|---|---|---|
| `clamp_scan` | the clamp factor c of the points of the scan: one job per intensity of the saturation curve and per node of the BSV ensembles; the responses go to a content-keyed store | `accept_all`: every value of each stored point (`docs/data/clamp_universality`) reproduced exactly | the clamp scans of the 3D hydrogen ensemble and trajectory-level runs |
| `trajectory_scan` | the multimode clamp with stochastic BSV waveforms: one job per number of modes, rate model, mean and seed, collected over the seeds | `accept_all`: the configured run against the stored run of the trajectory-level runs (rerun with the workflow and library 2.24.0 on 2026-10-31) | the trajectory-level runs  |
| `reproduce` | level 2 of the reproduction: one job per rule of `reproduce.toml` in a copy of the checkout, then the documents rebuilt on the recomputed results | the report of the level (`level2.json`) | `ultrafastq reproduce paper --level 2` on one node |
| `ensemble` | the ensemble of any medium of `ultrafastq.workflows.ensemble.MEDIA` at a point of `POINTS`: the native 3D solver (`tdse3d`, the grid rules of the Qprop campaigns) or the strong-field approximation without depletion (`undepleted`); one job per response of the ensemble into the content-keyed store, the ensemble averaged from the store | `accept_all`: each point against the stored one (`docs/data/ensembles/<point>.json`) exactly; a point without one is reported as new | the 3D node ensembles of the Qprop noble-gas runs and native 3D TDSE runs, the undepleted averages  |
| `external_references` | every comparison with an independent code (`benchmarks.independent`) in its own job and every stored output of an external program verified against its hashes | `report` (`report.json`): every available comparison passes and every reference verifies; a comparison whose code is not installed is listed as skipped | the comparisons of the record `independent_codes` run one after the other  |
| `validation_suite` | the validation suite: one job per record (the heavy tier by default, `--config tier=full` or `keys=[...]`), each in a fresh process with its dependencies (`ultrafastq.benchmarks.runner`), then the stored suite with the run's records | `ingest`: the run's suite against the stored one, check by check | the heavy records of the suite one after the other  |

## Running one

```bash
python -m pip install -e ".[workflows]"           # Snakemake and its SLURM executor (or requirements/workflows.txt)
ultrafastq workflow list
snakemake -s workflows/clamp_scan/Snakefile --profile profiles/local --directory runs/clamp accept_all
snakemake -s workflows/clamp_scan/Snakefile --profile profiles/della --directory $SCRATCH/clamp \
    accept_all --config 'points=["H_800_16c_M1_adk","H_800_32c_M1_adk"]'     # the target before --config, which takes every word after it
ultrafastq workflow command reproduce --profile della --directory $SCRATCH/level2     # the command, printed
```

`--directory` is where the run lives (its store, its jobs' outputs and Snakemake's state); an interrupted run resumes
from it. Every output has its provenance next to it (`<file>.prov.json`: the library version, the container image, the
hashes of the inputs, the command, the resources and the run time).

## Bringing the results in

```bash
ultrafastq workflow ingest clamp_scan --run runs/clamp --report ingest.md            # compare only
ultrafastq workflow ingest clamp_scan --run runs/clamp --apply --report ingest.md    # write into docs/data
ultrafastq workflow ingest reproduce --run $SCRATCH/level2 --rules clamp_theory --apply
```

The report lists every file as new, unchanged or changed, with its largest relative difference; it is the description of
the pull request that brings the results in (`gh pr create --body-file ingest.md`), so cluster results are reviewed like
code.

## Adding a workflow

Put its workers in `ultrafastq.workflows` (with tests: a job's result must equal the result computed in one process),
its `Snakefile` and `config.yaml` here, its entry in `ultrafastq.workflows.WORKFLOWS`, and its acceptance rule.
