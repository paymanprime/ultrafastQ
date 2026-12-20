# SPDX-License-Identifier: MIT
"""``python -m ultrafastq``: the ``ultrafastq`` command (:mod:`ultrafastq.cli`)."""
import sys

from .cli import main

if __name__ == "__main__":                   # worker processes (ultrafastq.reproduce.compute_suite) import this module
    sys.exit(main())
