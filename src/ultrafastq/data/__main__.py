# SPDX-License-Identifier: MIT
"""``python -m ultrafastq.data``: list, fetch, verify or stage the data deposits."""
import sys

from .deposit import main

sys.exit(main())
