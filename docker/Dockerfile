# syntax=docker/dockerfile:1
# The CPU image of ultrafastq: Python 3.12, the locked environment of the full test tier and the
# validation suite (requirements/validation.txt, installed with its hashes), and the package built from this checkout.
#   docker build -f docker/Dockerfile -t ultrafastq:local .
#   docker run --rm ultrafastq:local version
ARG PYTHON_IMAGE=python:3.12-slim-bookworm

FROM ${PYTHON_IMAGE} AS wheel
WORKDIR /src
COPY . .
RUN python -m pip install --no-cache-dir "build>=1.2" && python -m build --wheel --outdir /dist .

FROM ${PYTHON_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/paymanprime/ultrafastQ" \
      org.opencontainers.image.description="ultrafastQ: the library with its locked validation environment" \
      org.opencontainers.image.licenses="MIT"
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
COPY requirements/validation.txt /tmp/requirements.txt
RUN python -m pip install --require-hashes --no-deps -r /tmp/requirements.txt && rm /tmp/requirements.txt
COPY --from=wheel /dist/*.whl /tmp/
RUN python -m pip install --no-deps /tmp/*.whl && rm /tmp/*.whl && ultrafastq version
WORKDIR /work
ENTRYPOINT ["ultrafastq"]
CMD ["version"]
