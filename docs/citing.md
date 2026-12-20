# How to cite

If the library contributes to your work, cite

1. the release you used: Payman Kazemikhah, Ruolun Zhang, Byunghoon Kim, Xiangyu Luo, Zachary Ducorsky, Yu-Peng Zhu,
   Md. Shafayat Hossain and M. Zahid Hasan, *ultrafastQ: an open-source Python library for strong-field and attosecond
   quantum optics*, with its version (`ultrafastq.__version__`) and its DOI. Each release is archived on Zenodo with a
   DOI of its own (release 3.3.2: [doi:10.5281/zenodo.25430085](https://doi.org/10.5281/zenodo.25430085)), and the
   concept DOI [doi:10.5281/zenodo.25430084](https://doi.org/10.5281/zenodo.25430084) cites all of them and resolves to
   the latest; `CITATION.cff` holds the metadata;
2. the papers behind the models, records and data your results rest on.

The library notes what a session uses (the validation records it runs, the questions it asks with the records of their
evidence, the measured datasets it loads, the plugins it registers), and `ultrafastq.cite()` lists them with the
release:

```python
import ultrafastq
from ultrafastq.benchmarks import run_validation_suite

run_validation_suite(["heimerl2024"])
print(ultrafastq.cite())              # what to cite, with Heimerl et al., Nat. Phys. 20, 945 (2024)
print(ultrafastq.cite("bibtex"))      # the same as BibTeX entries
ultrafastq.citation.used()            # what the session used, by kind
```

`ultrafastq cite --records heimerl2024 spasibko2017 --format bibtex` does the same from the command line. A record that
validates the library itself (a closed form, an independent code, the library's own runs) has no source paper; a
preprint is marked as one.

Plugins (plugin API 1.0) are credited by their manifests and their authors in [the plugin catalogue](plugins.md); cite a
plugin as its authors ask.
