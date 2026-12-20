# Site profiles

Snakemake profiles for the workflows of `workflows/`. Pass one with `--profile profiles/<site>`.

| Profile | Where | What it sets |
|---|---|---|
| `local` | a workstation or one node | every core, the jobs in the current environment |
| `della` | Della (Princeton), SLURM | the account and partition to fill in; 900 jobs at a time (the limit is 1000 per user); short jobs grouped 60 to a SLURM job (jobs of at most 1 h run only two at a time per user); retries |
| `gpu` | one GPU node, SLURM | rules that ask for `gpu=1` get a GPU |
| `generic-slurm` | any SLURM cluster | a template: copy it to `profiles/<site>/` and set the site's limits |

The constraints of Della were found by hand in the 3D hydrogen ensemble runs
(`docs/long_runs/2026-09-26_hydrogen_ensembles_3d/specification.md`); the profile encodes them so that they are not
found again. Load the Python module in the shell that runs Snakemake, before any `set -u`: its environment passes to the
jobs. To run the jobs in the release's image instead, add `--software-deployment-method apptainer` and the image of the
release (`apptainer/ultrafastq.def`, built by the photoelectron and bunching runs).