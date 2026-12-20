## What this changes

<!-- The change and why. For a change that moves a number of the papers: the claim and the evidence that moved. -->

## Checklist

- [ ] Tests for the new behaviour; `python -m pytest` and `ruff check src tests` pass.
- [ ] A new model or claim has a benchmark record whose checks carry an evidence class.
- [ ] Public API: additions committed to the snapshot (`python -m ultrafastq.api_stability --update`); no removal outside `DEPRECATION_POLICY.md`.
- [ ] New namespaces have a layer; upward imports and files read outside the package are registered (`api_stability`, `release.REPOSITORY_PATHS`).
- [ ] Generated documents were regenerated, not edited.
