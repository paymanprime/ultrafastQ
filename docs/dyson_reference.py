# SPDX-License-Identifier: MIT
"""Store the quantities of the Dyson and dichroism checks (record ``molecules``) from a live PySCF run, for environments
without PySCF.

    python docs/dyson_reference.py

Writes ``src/ultrafastq/benchmarks/data/dyson_reference.json`` and ``docs/data/dyson_reference.json``.
"""
import json
from pathlib import Path

from ultrafastq.benchmarks.records_methods import dyson_values

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    import pyscf
    vals = dyson_values()
    vals["pyscf_version"] = pyscf.__version__
    for out in (ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "dyson_reference.json", ROOT / "docs" / "data" / "dyson_reference.json"):
        out.write_text(json.dumps(vals, indent=1) + "\n")
        print("wrote", out)
