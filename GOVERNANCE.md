# Governance

## Roles

- **Maintainers** merge pull requests, decide releases and appoint release managers. They are the team
  `@ultrafastq/maintainers` of [`.github/CODEOWNERS`](.github/CODEOWNERS).
- **Area owners** review the changes to their area: the cores, the solvers, validation and data, documentation, and
  release engineering. Each area is a team of `CODEOWNERS`.
- **Release managers** run the checklist of [`RELEASE.md`](RELEASE.md). The role rotates among the maintainers.
- **Contributors** propose changes through pull requests ([`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Decisions

- Pull requests are decided by lazy consensus: a change that its area owner approves, with no objection open, is
  merged.
- Changes to the cores need two maintainer approvals. The cores are the namespaces of the team `@ultrafastq/cores`
  in `CODEOWNERS`: `conventions`, `states`, `fields`, `gaussian_multimode`, `nongaussian`, `qo_core`, `results`, `uq`
  and `units`.
- A change that moves a number of the papers must show the evidence that changed with it (the evidence change log of
  the release).
- When reviewers disagree, the maintainers decide by simple majority and record the reasoning in the pull request.
- Deprecations follow [`DEPRECATION_POLICY.md`](DEPRECATION_POLICY.md).

## Becoming a maintainer

A contributor with sustained contributions in an area may be nominated by a maintainer; the maintainers agree by
lazy consensus.

## Support, recognition and outreach

- **Support.** Questions go to GitHub Discussions (the categories Q&A, Ideas and Show and tell, with their forms in
  `.github/DISCUSSION_TEMPLATE/`); bugs, model requests, datasets, predictions and plugin announcements are issues with
  their forms. A maintainer holds a quarterly online office hour, announced in Discussions.
- **Recognition.** Every contributor is listed in [`CONTRIBUTORS.md`](CONTRIBUTORS.md) (all-contributors); the
  authors of plugins are credited with their plugins in `docs/plugins.md` and in the release notes.
- **Outreach.** A tutorial session at a strong-field or quantum-optics meeting each year; a yearly user and developer
  meeting once the library has external users.

## Set by the authors at publication

The repository is not public yet. The following are set when it is published:

1. The GitHub organisation and the teams named in `CODEOWNERS`.
2. The private contacts for conduct reports and security reports.
3. The PyPI project, with trusted publishing for the release workflow (environment `pypi`).
4. The Zenodo integration of the repository. The concept DOI is recorded in `CITATION.cff` after the first release.
5. GitHub Discussions with its three categories, and the labels of `.github/labels.yml` (the workflow `labels.yml`).
6. The Read the Docs project of the site (`.readthedocs.yaml`), with a build for every release and for `main`.
