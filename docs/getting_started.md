# Getting started

## Install

```bash
python -m pip install ultrafastq             # NumPy and SciPy
python -m pip install "ultrafastq[viz]"      # with matplotlib, for the visual layer
```

The package holds the library and the data it reads; the tutorials and the tests are in the repository
(`git clone https://github.com/paymanprime/ultrafastQ.git`). From a checkout,
`python -m pip install -e ".[test]"`; the extras are listed in `pyproject.toml` (`validation`, `test`, `dev`, `qutip`, `viz`,
`notebooks`, `perf`, `jax`, `gpu`, `torch`, `dask`, `nested`, `chemistry`, `io`, `lab`, `interop`, `workflows` and `docs`).
The tutorials need `notebooks` (matplotlib and Jupyter); the notebooks that import an optional package also need its
extra: QuTiP (`qutip`: 0.3, 3.3, 5.7, 5.8, 7.4, 7.6, 7.15, 8.5, 8.6 and 8.7), PySCF (`chemistry`: 10.12 and 10.13) and h5py (`io`: 0.13), and
the 3D TDSE notebooks of chapter 10 keep their stated times only with Numba (`perf`), so
`python -m pip install -e ".[notebooks,qutip,chemistry,io,perf]"` installs what every tutorial uses. The locked environments of `requirements/` reproduce the environment of
a release with every package pinned by its hash:

```bash
python -m pip install --require-hashes --no-deps -r requirements/validation.txt
python -m pip install --no-deps -e .
```

`requirements/docs.txt` is the environment of the documentation: the site, and the notebooks with the optional engines
they use. The containers of `docker/` (CPU, TeX, CUDA, Qprop) and `apptainer/` carry the same environments
(`docker/README.md`).

## First steps

`ufq` is the short import name of the package: `import ufq` is `import ultrafastq`, and
`from ufq.drivers import BSVDriver` imports the same class as `from ultrafastq.drivers import BSVDriver`.

```python
from ufq.drivers import BSVDriver
from ufq.media import GasJet
from ufq.experiment import run_experiment
from ufq.utils import wavelength_nm_to_omega_au, intensity_wcm2_to_E0_au

# 800 nm, 1.5e14 W/cm2 on a hydrogen-like gas, driven by single-mode bright squeezed vacuum
omega = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)
out = run_experiment(BSVDriver(n_modes=1), GasJet(Ip=0.5), E0, omega, n_samples=10)
print(f"cutoff: H{out['classical_cutoff']:.0f} -> H{out['cutoff']:.0f}")
```

The [guide](../GUIDE.md) is the researcher's orientation: what the library is, the field map, the
on-ramps for theory, experiment design and data analysis, the conventions and the honest gaps. The
[tutorials](tutorials.md) are eleven chapters of notebooks with their outputs, from the fundamentals to atoms and
molecules.

## The command

`ultrafastq` (also `python -m ultrafastq`) runs the tooling of the library: `ultrafastq version`, `ultrafastq suite run`
(the validation suite, record by record), `ultrafastq reproduce paper --level N` (the reproduction levels), `ultrafastq
workflow` (the Snakemake workflows), `ultrafastq perf run`, `ultrafastq plugin list|check|new`
and `ultrafastq cite`.

## Reproducing the results

`ultrafastq reproduce paper --level 0` checks an installation with the default test run and the stored validation
suite; `--level 2 --no-paper` recomputes the workstation-scale results and compares them; level 3 is the long runs.

## Citing

`ultrafastq.cite()` lists what to cite for the work of a session, among them the papers behind the records and data
used ([how to cite](citing.md)).
