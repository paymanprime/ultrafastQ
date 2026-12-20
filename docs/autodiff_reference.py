# SPDX-License-Identifier: MIT
"""Store the quantities of the autodiff checks (record ``theory_core``) from a live JAX run, for environments without
JAX.

    python docs/autodiff_reference.py
"""
import json
from pathlib import Path

from ultrafastq.benchmarks.records_methods import autodiff_values

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    import jax
    vals = autodiff_values()
    vals["jax_version"] = jax.__version__
    for out in (ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "autodiff_reference.json", ROOT / "docs" / "data" / "autodiff_reference.json"):
        out.write_text(json.dumps(vals, indent=1) + "\n")
        print("wrote", out)
