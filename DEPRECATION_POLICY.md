# API stability and deprecation policy

ultrafastq follows semantic versioning (MAJOR.MINOR.PATCH).

## Stability tiers

Every top-level namespace is assigned a tier in `ultrafastq.api_stability`:

- **core** (`states`, `gaussian_multimode`, `nongaussian`, `semiclassical`, `drivers`, `media`, `experiment`,
  `propagation`, `quantum_streaking`, `measure`, `expdata`, `benchmarks`, `casestudies`, `provenance`, `utils`, `viz`):
  public symbols are not removed and their call signatures are not changed in a minor version. A removal or breaking change requires (1) a `DeprecationWarning`
  for at least two minor versions, emitted through `api_stability.deprecated(since, removal, alternative)`,
  and (2) a major version, with the symbol listed in `api_stability.REMOVED`.
- **experimental** (all other namespaces): may change in minor versions; every change is listed in
  `CHANGELOG.md`.

For the visual layer (`viz`) the guarantee covers its public names and signatures and the fields of its scene model.
The look of a figure (its layout, colours and glyph shapes) may change in a minor version: every visual baseline that
changes is rewritten with its reason (`tests/data/viz/CHANGES.md`) and listed in `CHANGELOG.md`.

The short import name `ufq` is the package `ultrafastq` itself under a second name: `ufq.<name>` is
the module `ultrafastq.<name>`, so it carries exactly the API, the tiers and the guarantees above, and it is kept for
as long as the package is.

## Promotion rule

A namespace enters the core tier at the earliest one minor version after its introduction, once its public
symbols have been exercised by the test suite for a full release. The candidates are listed in
`api_stability.PROMOTION_CANDIDATES` with the earliest version at which each may be promoted (`results`,
`serialization`, `recipes`, `units`: 1.58.0). A candidate stays in the experimental tier until a release promotes
it, and every promotion is recorded in the changelog; all four are experimental in this release.

`api_stability.stability("namespace.symbol")` returns the tier.

## Enforcement

`tests/api_snapshot.json` is the committed list of public symbols of every namespace.
`tests/test_api_snapshot.py` fails when a core symbol disappears without an entry in `REMOVED`, and when a
new public symbol appears without an updated snapshot (`python -m ultrafastq.api_stability --update`), so
that additions to the public surface are deliberate.

## The plugin API

The plugin API (`ultrafastq.plugins.PLUGIN_API`, 1.0; `docs/plugin_api.md`) is versioned separately from the library.
Within a major version its changes are additive (new kinds, new optional members and manifest keys), so a plugin written
for 1.0 works with every 1.x. A kind or a member is removed only in a new major version of the API, after a
`DeprecationWarning` for one minor version of it; the contract harness refuses a manifest of another major version or of
a newer minor version.

## Result dictionaries

Engines return dictionaries, and the typed schemas of `ultrafastq.results` (`Spectrum`, `GaussianResult`,
`Certification`, `DesignEstimate` and the others of that module) give them fields, units and a file format. The
namespace `results` is in the experimental tier: its schemas and their fields may change in a minor version, and
every change is listed in `CHANGELOG.md`. The guarantee of a core namespace covers the names and call signatures of
its public symbols, which is what `tests/api_snapshot.json` records; the keys of the dictionaries its functions
return are documented in their docstrings and are not part of the snapshot.

## Release cadence

Version numbers follow MAJOR.MINOR.PATCH (breaking API / new engines and
case studies / fixes). The changelog records every version, so that each
entry is reproducible; archived releases
(Zenodo, with a version DOI) are cut at milestones, and only those are meant
to be cited. The API snapshot test and the promotion rule above apply to
every version regardless of whether it is archived.
