# Contributing measured data

This guide is for experimental groups, and for anyone who digitizes published figures, who want their data compared
with the library's models. It describes what a deposit contains, under which licences, how the comparison is fixed
before the data are seen, and what the group receives in return. The library's acquisition registry
(`benchmarks.acquisition`, `docs/acquisition.md`) lists the data it is looking for; `docs/offers/` holds the offer
that would accompany a request for each of them.

## 1. What a deposit contains

A deposit is a dataset in the library's data standard, uqdata 1.0 (`expdata.uqdata`), stored as a directory or as one
HDF5 file:

| File | Content |
|---|---|
| `experiment.json` | the reference (key, DOI), the group and date, the apparatus (source, wavelength, pulse duration, target, geometry), the driver parameters with their uncertainties and calibrations, the conditions |
| `detector.json` | the detector: a `povm` adapter of the library with its parameters, or "ideal" with the reason; the calibration route and result; the dynamic range |
| `data/` | the observables, as arrays with their axes and units; counting (statistical), systematic and, for digitized figures, digitization uncertainties kept apart |
| `licence.json` | the licence, the redistribution rule and how a reader obtains the raw data |
| `provenance.json` | who converted what, from which files (with their SHA-256), with which script, when |
| `MANIFEST.json` | written by the library: the SHA-256 of every file and the content hash of the dataset |

`benchmarks.acquisition.deposit_template(key)` returns the skeleton of these files with every field to fill marked
`TO FILL`. `expdata.uqdata.validate(dataset)` reports every schema error at once; a deposit is accepted when it reports
none.

## 2. Licences

The redistribution rule is part of the dataset and is enforced:

- **full**: the data ship with the library;
- **moments only**: only moments or derived values ship (the Heimerl 2024 dataset is deposited this way);
- **derived values only**: only the derived quantities ship;
- **on request** and **none**: nothing ships; the file states how a reader obtains the data.

Anything short of "full" must state how to obtain the raw data. The group chooses the licence.

## 3. Digitized figures

A digitized curve carries its digitization uncertainty, from repeated digitizations (`digitization_uncertainty`) or
from the calibration of the axes (`axis_calibration_uncertainty`), and `from_digitized_csv` converts it. The
uncertainty enters the residuals of the comparison like any other.

## 4. The comparison is fixed before the data are seen

Every reproduction of measured data follows a reproduction protocol (`benchmarks.protocols`), registered with the
record before the comparison: the domain (which data points the model is claimed for, and why), the model (route,
level, fixed and fitted parameters), the detector (adapter, nuisance parameters, named alternatives), the statistic and
its assumption class, the acceptance criteria, the out-of-sample quantities (used in no fit), the extensions to test if
the criteria fail, and the rule of model comparison. `protocol_template(observable)` gives the standard choices for
counting moments, correlation functions and yield curves. Changing a protocol afterwards needs an amendment with its
reason and whether the data had been seen; the amendments are published (`statistical_protocols.amendment_log`).

Where the library has registered predictions for the experiment (`benchmarks.predictions`), they were registered
before the data and are scored as registered, whatever the outcome.

## 5. What the group receives

- A reproduction record in the library, co-owned by the group, with its protocol, its outcome (reproduced, partly
  reproduced or not reproduced) and every statistic of the comparison.
- The scores of the predictions registered for the experiment, with their calibration.
- The analysis pipeline: the scenario of the apparatus (`scenario.Scenario.preset`), the detector model and the
  protocol, runnable by anyone.
- The comparison in the validation report of the release (`docs/validation_report.html`) and in the evidence change
  log.

## 6. How to deposit

1. Fill the template (`deposit_template`) or convert existing files with a converter of `expdata.uqdata`.
2. Validate it (`validate`) and write it (`write_dataset`), which adds the manifest.
3. Agree the protocol (from `protocol_template`) and register it before the comparison.
4. Open a pull request with the dataset under `src/ultrafastq/benchmarks/data/uqdata/<key>/`, or send it to the maintainers.
