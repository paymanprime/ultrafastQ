# Contributing to ultrafastQ

Contributions of code, benchmark records, measured data, predictions and plugins are welcome. The library holds
one rule above the others: every number it reports is backed by evidence that a reader can rerun. Most of what
follows is how a change keeps that rule.

## Setting up

```bash
git clone https://github.com/paymanprime/ultrafastQ.git
cd ultrafastQ
python -m pip install -e ".[dev,validation]"
pre-commit install
ultrafastq version          # the library, Python and the optional packages found
```

To work in the locked environment of the validation suite (Python 3.12):

```bash
python -m pip install --require-hashes --no-deps -r requirements/validation.txt
python -m pip install --no-deps -e .
```

A change of the dependencies of `pyproject.toml` regenerates the locks: `python tools/update_locks.py`, then `ultrafastq release locks`.

## Running the tests

```bash
python -m pytest                                   # the default selection: fast and property tiers
python -m pytest -o addopts="" -m convergence      # the convergence tier
python -m pytest -o addopts="" -m crosscheck       # the cross-check tier
ruff check src tests                               # the lint gate (a test enforces it)
```

The validation suite runs once per test session through its runner (`ultrafastq.benchmarks.runner`): the records of
the stored suite (`paper/data/validation_suite.json`) and of `.pytest_cache/suite_records` whose dependencies are
unchanged are reused, the others computed (`ULTRAFASTQ_SUITE_JOBS` processes). After a change, `ultrafastq suite
status` lists the stale records and why; `ultrafastq reproduce suite --jobs N` stores them again, and the pull request
carries the new stored suite. A script that runs the suite in processes must guard its main code with
`if __name__ == "__main__":`.

## What a change needs

- **Tests.** New behaviour comes with tests; a new model or a new claim comes with a benchmark record whose
  validators return `ValidationResult`s with an evidence class (CF, MI, MP, IC, RD, XR, AR; see
  `docs/evidence_gates.md`). A check that fails for a documented reason goes into `KNOWN_FAILURES`, never into a
  looser tolerance.
- **The public API.** Additions are committed to the snapshot deliberately
  (`python -m ultrafastq.api_stability --update`); removals and breaking changes follow
  [`DEPRECATION_POLICY.md`](DEPRECATION_POLICY.md).
- **The layering.** A new namespace takes a layer in `api_stability.LAYERS` (or `INFRASTRUCTURE`); an import from a
  lower layer to a higher one is registered in `api_stability.UPWARD_EDGES` with its reason. `python
  tools/gen_architecture.py` regenerates `docs/architecture.md` and the import contracts (`.importlinter`), which
  `lint-imports` checks.
- **Code quality.** The cores of `[tool.ultrafastq.typing] strict` stay typed strictly (`python tools/typing_gate.py`,
  mypy); the coverage of the fast tier stays above the floors of `[tool.ultrafastq.coverage]` (`python
  tools/coverage_report.py coverage.xml --check`); every source of the package starts with its SPDX licence header;
  an optional dependency is behind an extra and an import guard. `pre-commit install` runs the hooks of
  `.pre-commit-config.yaml` on every commit; `docs/dead_code.md` is the dead-code report of the release.
- **Workflows.** A long computation is a workflow of `workflows/`: its workers in `ultrafastq.workflows` with a test that
  a job's result equals the result computed in one process, its `Snakefile`, `config.yaml` and acceptance rule
  (`workflows/README.md`).
- **Performance.** A faster kernel keeps the reference and equals it (bit for bit where the arithmetic is the same, within a stated
  tolerance otherwise), with a test; a change to a tracked kernel runs `ultrafastq perf run --compare
  docs/data/performance_baselines.json`, and `ultrafastq perf update` stores new baselines with the release.
- **The validation suite.** A validator returns its checks and reads its data through `get_benchmark` and files of the
  package or the checkout, so that the runner sees what it depends on; it holds no state between calls.
- **Stored results.** A script that writes a stored result (`docs/data`, the package data) is a rule of
  `reproduce.toml` with its steps and outputs; a stored result that no script recomputes is a `[[stored]]` entry
  with its kind and origin. `ultrafastq reproduce paper --level 2 --only <rule> --no-paper` reruns a rule and
  compares it.
- **Determinism.** No global random state (`np.random.seed`, the legacy `np.random` functions, the `random` module) and no numba
  `fastmath`; a function that draws random numbers takes `rng`, and one that falls back to an unseeded generator is registered in
  `ultrafastq.determinism.UNSEEDED_DEFAULTS`; an ARPACK eigensolver call (`eigsh`, `eigs`, `svds`) passes a start vector `v0`
  (`ultrafastq determinism scan`).
- **Files outside the package.** Code that reads or writes a file of the checkout outside `src/ultrafastq` (`docs/`,
  `tests/`) is registered in `ultrafastq.release.REPOSITORY_PATHS`; data that the library needs at run time live in
  the package and are covered by the `package-data` globs of `pyproject.toml`. An installed wheel has no checkout.
- **Generated documents.** Files marked "generated; do not edit" (the evidence gates, the question catalogue, the
  check classes, the validation report and the evidence change log, the certificate audit, the acquisition registry
    and the offers, and `docs/COMPANION.md`) are regenerated by their generators, never edited by hand.
- **Claims.** A change that moves a claimed number shows it: the evidence change log of the release names the claim
  and the evidence that changed with it.
- **Documentation.** A public function or class of a validated namespace (`conventions`, `units`, `citation`)
  documents its parameters in numpydoc sections, and examples in docstrings run as doctests
  (`tests/test_docs_site.py`). The site builds with warnings as errors (`sphinx-build -W --keep-going -b html docs
  docs/_build/html`; `docs/gen_site.py` writes its generated pages), and `python tools/check_links.py` checks the
  relative links of the documents. The tutorials run under `pytest --nbmake --nbmake-timeout=300 tutorials` (five
  minutes a cell at most). They are written as percent-format sources in `tutorials/_sources/` (one file per notebook,
  a `chapter.toml` per chapter): edit the source, then `python tools/build_tutorials.py <chapter>` builds and executes
  the notebook (`tests/test_tutorials.py` checks that every stored notebook agrees with its source).

Describe the change in the pull request; the release manager writes the changelog entry of the release
([`RELEASE.md`](RELEASE.md)).

## Adding to the visual layer

A figure of `ultrafastq.viz` states where each of its numbers comes from, so an addition to the layer comes with the
code that draws it and the checks that hold it:

- **The entry and its example.** A card is a spec (`viz.register_spec(viz.AdapterSpec(...))`) with its `example`, a
  constructor the docs and the tests build; a mechanism view an entry of the catalogue (`viz.register_mechanism`,
  drawn at its defaults unless it names its `example`); a result view a `ResultView` whose `example` makes a result
  with the producer's own call and ends with `viz.draw(result)`. An example is the code a user would type: the gallery
  prints it and draws what it draws, and the baseline draws the same code.
- **An anchor test.** The number the figure prints against its library call or a closed form, not only that it draws
  (`tests/test_viz_anchors.py`, `tests/test_viz_mechanisms_anchors.py`); a view states its validity from a statement
  it names, never ✓ without a check.
- **A baseline.** `python tools/viz_baselines.py --update --reason "why"` writes the image, its SHA-256 and the reason
  to `tests/data/viz/BASELINES.json` and a line to `tests/data/viz/CHANGES.md`; a baseline changes only so, with its
  reason. The baselines are compared in the environment they were drawn in (matplotlib and FreeType, recorded in
  `BASELINES.json`); elsewhere the comparison is skipped, and level 0 of the reproduction fails on a skipped one.
- **The gallery.** `python tools/build_gallery.py` regenerates `docs/gallery.md` and its pages (and the index of
  the notebooks that draw each entry); `--only NAME` draws an entry for review; `--check` is in the tests.
- **A notebook's placement.** A tutorial that draws the new figure names it in its chapter's manifest
  (`tutorials/_sources/<chapter>/chapter.toml`, `figures = ["mechanism:three_step@3"]`), and a view lists the
  notebooks that draw it (`MechanismView.notebooks`).
- **The changelog** names the addition, and the baselines it changed.

The [visual guide](docs/visual_guide.md) shows the calls; the [visual language](docs/visual_language.md) holds the
colours, the type and the glyphs a figure may use; [`docs/plugin_api.md`](docs/plugin_api.md) says how a plugin draws.

## Data, predictions and plugins

- **Measured data:** [`docs/contributing_data.md`](docs/contributing_data.md) describes a deposit in the uqdata 1.0
  standard, the licences, digitized figures and the protocol registered before the comparison.
- **Predictions** are registered before the data (`ultrafastq.benchmarks.predictions`) and scored as registered.
- **A first contribution:** issues labelled `good first record` ask for a benchmark record: a published paper's
  numbers in `benchmarks.datasets`, a validator that returns `ValidationResult`s with their evidence classes, and the
  paper's page in the reproduced-papers gallery of the site, which is generated from them.
- **Plugins** implement plugin API 1.0 ([`docs/plugin_api.md`](docs/plugin_api.md)): an entry point in the group
  `ultrafastq.plugins`, a manifest that names the plugin's evidence, and the contract harness passed
  (`ultrafastq plugin check`); `ultrafastq plugin new NAME` writes one from the template. A plugin of the
  repository (`packages/`) is listed in [`docs/plugins.md`](docs/plugins.md), which `docs/gen_plugin_catalogue.py`
  regenerates; see also [`docs/extending.md`](docs/extending.md).

## Pull requests and review

The pull-request template lists what reviewers check. The owners of each area are named in
[`.github/CODEOWNERS`](.github/CODEOWNERS); changes to the cores need two approvals
([`GOVERNANCE.md`](GOVERNANCE.md)).

## Conduct and security

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately, as
[`SECURITY.md`](SECURITY.md) describes, not in a public issue.
