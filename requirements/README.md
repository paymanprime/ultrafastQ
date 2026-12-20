# Locked environments

Each file pins every package of an environment of the library, with hashes, for Python 3.12 on x86-64 Linux . They are
written by uv from `pyproject.toml` (and `cuda.in`); the header of each file records the command, and `python
tools/update_locks.py` reruns them all. `ultrafastq release locks` checks that every lock pins each requirement of its
extras within the requirement's specifier.

| File | Extras | For |
|---|---|---|
| `core.txt` | none | the package alone |
| `test.txt` | test | the fast and property tiers |
| `validation.txt` | test, validation, perf, io, chemistry | the full test tier and the validation suite; the CPU image |
| `paper.txt` | the same and viz | the build of the documents; the TeX image |
| `docs.txt` | docs | the documentation |
| `dev.txt` | dev | development |
| `cuda.txt` | as validation, with `cuda.in` (JAX and CuPy for CUDA 12) | the CUDA image |

```bash
python -m pip install --require-hashes --no-deps -r requirements/validation.txt
python -m pip install --no-deps -e .
```
