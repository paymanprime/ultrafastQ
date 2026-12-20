"""Shared fixtures.

``validation_suite`` is the benchmark validation suite, once per session, from
:func:`ultrafastq.benchmarks.runner.run_suite`: the records of the stored suite
(``paper/data/validation_suite.json``) and of the session cache
(``.pytest_cache/suite_records``, or ``ULTRAFASTQ_SUITE_CACHE``) that are
current -- whose code, data files, registry entries and packages hash as they
did when they were computed -- are reused, and the others are computed, each
in its own process (``ULTRAFASTQ_SUITE_JOBS`` at a time, one by default), and
cached.  A change to one validator or to the code of a few records recomputes
those records only.  ``--no-suite-cache`` computes every record.
"""

import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--no-suite-cache", action="store_true", default=False,
                     help="compute every record of the validation suite, reusing none")


def _cache_dir() -> str:
    return os.environ.get("ULTRAFASTQ_SUITE_CACHE") or os.path.join(os.path.dirname(__file__), "..", ".pytest_cache",
                                                                     "suite_records")


@pytest.fixture(scope="session")
def validation_suite(request):
    from ultrafastq.benchmarks.runner import run_suite

    fresh = request.config.getoption("--no-suite-cache")
    suite = run_suite(jobs=int(os.environ.get("ULTRAFASTQ_SUITE_JOBS", "1")), cache=_cache_dir(), stored=not fresh,
                      recompute=fresh)
    suite.pop("entries", None)
    return suite
