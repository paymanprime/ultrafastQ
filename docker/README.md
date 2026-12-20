# Containers

The images of the library. Each image that carries the library installs a locked environment of `requirements/` with
its hashes and the package built from the checkout, and pins the thread counts of BLAS, OpenMP and numba to one; the
Qprop image holds Qprop's serial programs and their drivers alone.

| Image | File | Contents | Built by |
|---|---|---|---|
| CPU | `Dockerfile` | Python 3.12, `requirements/validation.txt`, the package | the release workflow (`ghcr.io/ultrafastq/ultrafastq:<version>`) |
| TeX | `Dockerfile.tex` | `requirements/paper.txt`, TeX Live with revtex, pandoc, poppler; runs `ultrafastq paper check` on a mounted checkout | the release workflow (`ghcr.io/ultrafastq/ultrafastq-tex:<version>`) |
| CUDA | `Dockerfile.cuda` | the CUDA 12 runtime, `requirements/cuda.txt` (JAX and CuPy for CUDA 12), the package | `.github/workflows/containers.yml`, by hand |
| Qprop | `Dockerfile.qprop` | Qprop 3.2 from its checksummed tarball and the drivers of `docs/long_runs/qprop` | `.github/workflows/containers.yml`, by hand, with the tarball |
| Apptainer | `../apptainer/ultrafastq.def` | the CPU image of a release, for clusters without Docker | on the cluster: `apptainer build --build-arg VERSION=<version> ultrafastq.sif apptainer/ultrafastq.def` |

```bash
docker build -f docker/Dockerfile -t ultrafastq:local .
docker run --rm ultrafastq:local version
docker build -f docker/Dockerfile.tex -t ultrafastq-tex:local .
docker run --rm -v "$PWD":/work ultrafastq-tex:local paper check
```

**What is tested where.** The images are built by the release workflow, which reaches the container registries. What the
images do is tested without them: `ultrafastq release dist-check --install --lock
requirements/validation.txt` builds the wheel, installs the locked environment with `--require-hashes` and the wheel
into a clean environment and runs the smoke test, as the CPU image does; `ultrafastq release locks` checks every lock.
The release workflow builds and pushes the CPU and TeX images and records their digests with the release. The CUDA and
Qprop images need hardware or a tarball that the hosted runners lack; the Qprop image is validated by the photoelectron
and bunching runs (`docs/long_runs/2026-10-10_bunching_photoelectrons/specification.md`).

**Qprop.** The tarball is not redistributed. Download `qprop_v3.2.tar.gz` from www.qprop.de into `docker/qprop/`; the
build checks its SHA-256 (`441b3f0b…785df`, recorded in `src/ultrafastq/benchmarks/data/external/references.json`).
