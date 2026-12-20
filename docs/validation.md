# Validation

Every release carries its validation report: one self-contained page generated from the evidence graph
(`ultrafastq.benchmarks.report.validation_report`), with the evidence by class and by direction, the capabilities of the
question layer, the plugins with the evidence classes of their records, the claims with their sources, the
datasets and their reproduction protocols, the independent codes, the certificates and their audit, the predictions and
their calibration, the statistical protocols, the gaps, the watch-list, the acquisition registry, the evidence
changelog and a dashboard of every check.

**[Open the validation report](validation_report.html).**

The pages of this section are its parts in Markdown: the evidence gates of the research directions, the comparisons with
independent codes, the statistical protocols, the certificate audit, the evidence change log between releases, the
coverage matrix of the engines and the acquisition registry. The reproduced-papers gallery gives every record that
compares the library with published data its own page.

The suite itself runs record by record (`ultrafastq suite run`); its stored copy (`paper/data/validation_suite.json`)
keeps every record with what it computed from, and `ultrafastq suite status` names the records a change makes stale.
