"""Store PySCF's H2+ (R = 2 bohr) energies over a basis sequence, the independent-code reference of the partial-wave
solver.  The validation suite recomputes them live when PySCF is installed and reads this file otherwise; its SHA-256 is
recorded in benchmarks/data/external/references.json (reference pyscf_h2plus_r2).

The run is single-threaded and the energies are rounded to 1e-11 hartree (the SCF converges to 1e-9): the threads of a
run move their last digits, and the file, pinned by its SHA-256, must come back the same bit for bit when level 2 of the
reproduction recomputes it.

    python docs/pyscf_h2plus.py      # writes src/ultrafastq/benchmarks/data/external/pyscf_h2plus_r2.json
"""
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                   # before NumPy and PySCF are imported
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import pyscf  # noqa: E402
from pyscf import lib  # noqa: E402

from ultrafastq.tdse3d.molecular_structure import linear_molecule_from_pyscf  # noqa: E402

lib.num_threads(1)
DIGITS = 11                                                # decimals of a hartree kept
rows = {}
for basis in ("cc-pvdz", "aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z"):
    s = linear_molecule_from_pyscf([("H", 1.0), ("H", -1.0)], charge=1, basis=basis)
    rows[basis] = {k: round(float(s[k]), DIGITS) for k in ("e_electronic", "e_tot", "homo_energy")}
out = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "external" / "pyscf_h2plus_r2.json"   # package data
out.write_text(json.dumps({"pyscf_version": pyscf.__version__, "method": "rohf", "R_bohr": 2.0, "rounded_decimals": DIGITS,
                           "threads": 1, "energies": rows}, indent=1))
print(f"wrote {out}")
