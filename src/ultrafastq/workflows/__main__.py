# SPDX-License-Identifier: MIT
"""``python -m ultrafastq.workflows``: the workflows and the site profiles (``ultrafastq workflow list``)."""
import sys

from ..cli import main

if __name__ == "__main__":
    sys.exit(main(["workflow", "list"]))
