# Security policy

## Supported versions

Security fixes go into the latest minor release line, as patch releases. Older lines receive no fixes.

## Reporting a vulnerability

Report it privately, through the private vulnerability reporting of the GitHub repository ("Report a
vulnerability" on the Security tab), not in a public issue. The maintainers assess the report and release a fix as
a patch release. The fix is announced in the changelog and in a security advisory that credits the reporter, unless
the reporter prefers otherwise.

## What the library does and does not do

- The library opens a network connection in one place and only on request: `ultrafastq.data.fetch`
  (`python -m ultrafastq.data fetch NAME`) downloads the files of a named data deposit that the local cache does not
  hold, over HTTP(S), from the mirrors it is given (the `mirrors` argument, `$ULTRAFASTQ_DATA_MIRRORS`) and from the
  URLs of the manifest shipped with the library. A file enters the cache only when its size and SHA-256 digest match
  that manifest; `offline=True` or `$ULTRAFASTQ_OFFLINE=1` uses the cache alone. No other function of the library
  connects to the network. The commands that start other programs (`ultrafastq release dist-check`, which runs
  `build` and, with `--install`, `pip`; `ultrafastq workflow run`, which runs Snakemake) leave their connections to
  those programs.
- The library's data are JSON, CSV, NPZ (read with `allow_pickle=False`) and HDF5 files. A pickle is read in two
  places, each time a file the user names: `ultrafastq determinism repeat --reference SUITE.pkl`
  (`determinism.repeat_check`) loads the pickled validation suite it compares with, and `ultrafastq paper build
  --suite SUITE.pkl` hands a pickled suite to the generators of the documents, which load it. Loading a pickle executes
  code: pass only a suite written by a run of your own.
- The test suite and the build of the documents cache the validation suite as a pickle (under `.pytest_cache` and in the build
  directory). For the same reason, never place a cache from an untrusted source there.
- Releases are built by the release workflow from a tag, signed with Sigstore and published with a CycloneDX
  software bill of materials (SBOM). The signatures are attached to the release page, with the digests of the
  container images; the locked environments of `requirements/` install with `--require-hashes`.
