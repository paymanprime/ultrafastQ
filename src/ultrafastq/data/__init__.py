# SPDX-License-Identifier: MIT
"""Data deposits fetched on demand with checksums (:mod:`ultrafastq.data.deposit`), and the table of earlier names
(:func:`renamed`)."""
import json as _json
from functools import lru_cache as _lru_cache
from pathlib import Path as _Path

from .deposit import (
    Deposit,
    DepositError,
    DepositFile,
    DepositIntegrityError,
    DepositNotAvailable,
    cache_root,
    deposits,
    fetch,
    register_deposit,
    sha256_file,
    stage,
    verify,
)

__all__ = ["Deposit", "DepositFile", "DepositError", "DepositNotAvailable", "DepositIntegrityError", "deposits", "register_deposit",
           "cache_root", "sha256_file", "fetch", "verify", "stage", "renamed"]


@_lru_cache(maxsize=1)
def renamed() -> dict:
    """The names that records, stored suites and reproduction reports written by ultrafastq 2.x carry, with the current
    names: ``rules`` (old -> new), ``records`` (old -> new, or the list of records its checks went to), ``checks``
    ("record/check" -> "record/check"), ``presets`` and ``files`` (old path -> new path)."""
    return _json.loads((_Path(__file__).with_name("renamed.json")).read_text(encoding="utf-8"))
