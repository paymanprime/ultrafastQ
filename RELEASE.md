# Release checklist

A release is cut from a signed tag `vX.Y.Z`. The release workflow (`.github/workflows/release.yml`) does the
automated part. This checklist covers the parts that need a person, in order.

## Before the tag

1. **Version.** Follow semantic versioning on the public API (`tests/api_snapshot.json`): a patch release fixes, a
   minor release may add, and a major release may remove what [`DEPRECATION_POLICY.md`](DEPRECATION_POLICY.md)
   allows.
2. **Changelog.** Write the entry `## [X.Y.Z] — YYYY-MM-DD` of `CHANGELOG.md`: what is new, what changed, the
   tests, and the evidence that moved.
3. **Bump.** Run `ultrafastq release bump X.Y.Z --date YYYY-MM-DD`. It writes the version into every version site
   (`ultrafastq.release.VERSION_SITES`) and the release date into `CITATION.cff`. Then run
   `ultrafastq release check`, which must report no problem, and `python tools/gen_pypi_readme.py`: it writes
   `README.pypi.md`, the package's description on a package index, which is `README.md` with every relative link made
   an address in the repository at the tag `vX.Y.Z` (run it again after any later change of the README).
4. **API snapshot.** Review the additions and run `python -m ultrafastq.api_stability --update`. Removals need a
   major version and an entry in `api_stability.REMOVED`.
5. **Deprecations.** Remove what has passed its removal version (major releases only) and list it in the changelog.
6. **Validation suite and generated documents.** First store the validation suite of the release, record by record
   with what each depends on (`ultrafastq reproduce suite --trace --jobs N`: the records that are not current are
   recomputed); `ultrafastq suite status --require-current` must then pass. The documents below are generated from the
   stored suite, and the tutorials that report it (7.14 and 7.15) are executed after it is stored, so that their
   outputs describe the suite of the release. Then regenerate the documents of the release:
   - the evidence snapshot (`benchmarks.evidence.save_snapshot`);
   - the validation report and the evidence change log (`benchmarks.report`);
   - the gates, the catalogue and the check classes (`benchmarks.evidence_gates`);
   - the certificate audit (`docs/gen_certificate_audit.py`);
   - the architecture and the gates of the code: `python tools/gen_architecture.py`, `python tools/typing_gate.py`,
     `lint-imports`, the coverage of the fast tier (`tools/coverage_report.py`) and `python tools/dead_code_report.py`,
     measured into `docs/data/quality.json`;
   - the plugin catalogue (`docs/gen_plugin_catalogue.py`: `docs/plugins.md`, `docs/data/plugin_catalogue.json` and
     the protocols of `docs/plugin_api.md`), before the report and the catalogue of questions, which read it;
   - the acquisition registry and the offers (`benchmarks.acquisition`);
   
   - the site: `sphinx-build -W --keep-going -b html docs docs/_build/html` (its generated pages from the stored suite),
     the tutorials (`python tools/build_tutorials.py`: every notebook built from its source and executed with the
     release in a scratch directory, its outputs stored without the timestamps of the cells, and the indexes) and the
     links
     (`python tools/check_links.py`);
   - the visual layer, after the tutorials (whose figure records say which notebooks draw each entry):
     `python tools/gen_visual_language.py`; `python tools/build_gallery.py` (the gallery's pages and
     `src/ultrafastq/viz/drawn_in.py`), then `python tools/build_gallery.py --images DIR` in the baseline environment
     (`tests/data/viz/BASELINES.json` names matplotlib and FreeType), which writes the quality report
     `docs/data/visual_quality.json` and fails on its gates, and `python tools/build_gallery.py` again (the index
     prints the report's summary); `python tools/viz_baselines.py`, every baseline the same image, and a baseline
     changed only with `--update --reason` (recorded in `tests/data/viz/CHANGES.md`); the site's PDF sources
     (`sphinx-build -b latex docs docs/_build/latex` and `python tools/check_latex_images.py docs/_build/latex`).
7. **Tests.** Run the full test tier (fast, property, convergence and cross-check) and the test that recomputes every
   record of the validation suite and compares it with the stored one, bit for bit (`pytest -m validators`,
   `ULTRAFASTQ_SUITE_JOBS` processes), in the baseline environment of the visual layer: level 0 of the reproduction
   fails when a pixel comparison was skipped. Record the run in `paper/data/test_run.json`.
8. **Distributions and performance.** Run `ultrafastq perf update` (the baselines of the tracked kernels and the
   measured section of `docs/performance.md`). Run `ultrafastq release locks`, and `ultrafastq release dist-check --install` (also with
   `--lock requirements/validation.txt --venv-python python3.12`). It builds the sdist and the wheel, checks their
   metadata and contents, installs the wheel into a new environment and runs validators that read the package's
   data there.
9. **Documents and reproduction.** With the suite of step 6 stored and still current (`ultrafastq suite status
   --require-current`), build the documents of the release in the checkout that holds their sources:
   `ultrafastq paper build --update` regenerates their numbers and tables and builds and checks them. Run level 1 of
   the reproduction, `ultrafastq reproduce paper --level 1 --update --record` (the documents with their figures from
   the stored results, the trace of what they read, the measured run). The recorded run rewrites
   `docs/data/reproduce_runs.json`, which the figure and the table of the reproduction levels read: build the
   documents once more with their figures, `ultrafastq paper build --figures --update`, so that both show the level-1
   run of this release; `ultrafastq paper check` must then pass. Put the two guides in `Use Guides/` and regenerate
   `docs/COMPANION.md` from the first.
10. **Cluster results.** Bring a workflow's results in with `ultrafastq workflow ingest NAME --run DIR --apply
    --report ingest.md`, and open the pull request with the report. Returned files carry the directories of the
    computing account, the account the scheduler charged and the names of the hosts: before they are committed, run
    `python tools/scrub_identifiers.py docs/long_runs --host-prefix PREFIX [--name ACCOUNT_NAME=ACCOUNT] --apply`
    (PREFIX: what the cluster's host names begin with), then record the digests of the files as stored. The command
    without `--apply` is the check, which `tests/test_identifiers.py` runs on every text file of the checkout together
    with the rule that the only e-mail addresses are those of the authors.
11. **Data deposits.** Deposit large stored results on Zenodo as their own records and cite them from the library;
    never deposit data under a restrictive licence (only derived values, with how to obtain the originals). Pass the
    files of a deposit through `tools/scrub_identifiers.py` before the upload (archives unpacked and packed again),
    and record their sizes and digests in `ultrafastq/data/deposits.json` as uploaded.

## The tag

12. Tag and push: `git tag -s vX.Y.Z -m "ultrafastq X.Y.Z"` and `git push origin vX.Y.Z`.
    A version's files on PyPI are final: a file cannot be replaced, and a deleted version's number cannot be used
    again, so a correction is a new version.
13. The release workflow then:
    - checks that the tag names the version (`ultrafastq release check --tag vX.Y.Z`);
    - runs the tests and builds and checks the distributions;
    - signs the distributions with Sigstore and writes a CycloneDX SBOM;
    - publishes to PyPI through trusted publishing;
    - creates the GitHub release with the changelog entry as notes, attaching the distributions, their signatures,
      the SBOM, the validation report and the evidence change log.
    Where the workflow does not run, the same by hand: `ultrafastq release dist-check --outdir DIR --install` builds
    and checks the two files of `DIR/dist`; upload them with `python -m twine upload DIR/dist/*` (user `__token__`,
    an API token of the PyPI account as the password), after a rehearsal on TestPyPI
    (`--repository testpypi`) whose project page shows the description as PyPI will.
14. The Zenodo integration archives the GitHub release and mints its version DOI. After the first release, record the concept DOI in `CITATION.cff` and the README.

## After the release

15. Check the PyPI page, the GitHub release and the Zenodo record.
16. Announce the release with the changelog entry.
